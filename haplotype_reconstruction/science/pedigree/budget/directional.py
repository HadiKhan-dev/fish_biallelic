"""Each potential dyad scored in the direction child i -> candidate parent j."""

import math

import numpy as np
from numba import prange

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .parameters import (
    B_SCALE,
    D_DONOR_HOMO,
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
from .preprocessing import _DENSE_WIDTH_LIMIT, _gbdt_eval

# Block width for dense K <= _DENSE_WIDTH_LIMIT per-bin allele counting (<= 256 KiB scratch).
_COUNT_BLOCK_BINS = 256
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
    "obs local raw raw_dispersed components long local_het raw_het same exposure exposure_reverse "
    "donor_switch offspring_switch shared loss donor_forced recipient_forced overlap outside rare "
    "rare_excess switch_per_component share_fraction unexplained noncoin rare_homo "
).split()
NAMES += (
    "ABA unique changes volatility strength global_ABA global_unique global_changes global_volatility "
    "global_strength other_ABA other_unique other_changes other_volatility other_strength "
).split()
NAMES += "median_conf median_opposite min_candidate min_other ncomp bins".split()
assert len(NAMES) == 47


@kernel(overloads=OVERLOADS["directional.error_rates"], cache=True, nogil=True, parallel=True)
def error_rates(r, ends):
    n, b, _ = r.shape
    stats = np.zeros((n, 5))
    if b == 0 or n == 0:
        return stats
    K = max(1, int(r.max()) + 1)
    if K <= _DENSE_WIDTH_LIMIT:
        block = _COUNT_BLOCK_BINS if b > _COUNT_BLOCK_BINS else b
        count = np.zeros((block, K), np.int32)
        lo = 0
        for hi in ends:
            if hi <= lo:
                lo = hi
                continue
            for b0 in range(lo, hi, block):
                b1 = b0 + block if b0 + block < hi else hi
                width_b = b1 - b0
                for jj in range(width_b):
                    for a0 in range(K):
                        count[jj, a0] = 0
                for i in range(n):
                    for j in range(b0, b1):
                        a = r[i, j, 0]
                        c = r[i, j, 1]
                        if a >= 0 and c >= 0:
                            jj = j - b0
                            count[jj, a] += 1
                            count[jj, c] += 1
                for i in prange(n):
                    priv = 0
                    for j in range(b0, b1):
                        a = r[i, j, 0]
                        c = r[i, j, 1]
                        if a >= 0 and c >= 0:
                            jj = j - b0
                            if a == c:
                                if count[jj, a] <= 2:
                                    priv += 2
                            else:
                                if count[jj, a] <= 1:
                                    priv += 1
                                if count[jj, c] <= 1:
                                    priv += 1
                    stats[i, ER_PRIVATE] += priv
            lo = hi
    else:
        # Sort-based sparse fallback (O(N) RAM, O(B N log N) time) avoiding O(B K) allocation.
        buf = np.empty(2 * n, np.int64)
        lo = 0
        for hi in ends:
            if hi <= lo:
                lo = hi
                continue
            for j in range(lo, hi):
                m = 0
                for i in range(n):
                    a = r[i, j, 0]
                    c = r[i, j, 1]
                    if a >= 0 and c >= 0:
                        ii = np.int64(i)
                        buf[m] = (np.int64(a) << np.int64(32)) | ii
                        buf[m + 1] = (np.int64(c) << np.int64(32)) | ii
                        m += 2
                if m == 0:
                    continue
                order = np.argsort(buf[:m], kind="mergesort")
                s_idx = 0
                while s_idx < m:
                    first_key = buf[order[s_idx]]
                    allele = first_key >> np.int64(32)
                    e_idx = s_idx + 1
                    while e_idx < m and (buf[order[e_idx]] >> np.int64(32)) == allele:
                        e_idx += 1
                    if first_key == buf[order[e_idx - 1]]:
                        stats[first_key & np.int64(0xFFFFFFFF), ER_PRIVATE] += e_idx - s_idx
                    s_idx = e_idx
            lo = hi
    for i in prange(n):
        lo = 0
        cov_i = 0.0
        chg_i = 0.0
        vol_i = 0.0
        aba_i = 0.0
        for hi in ends:
            x = y = v = w = -1
            run = 0
            n_trans = 0
            for j in range(lo, hi):
                a = r[i, j, 0]
                c = r[i, j, 1]
                if a < 0 or c < 0:
                    continue
                if a > c:
                    a, c = c, a
                cov_i += 1.0
                if x == a and y == c:
                    run += 1
                else:
                    if x >= 0:
                        chg_i += 1.0
                        wt = 0.5 if n_trans == 0 else 1.0
                        vol_i += wt * math.exp(-run / VOLATILITY_RUN_SCALE)
                        n_trans += 1
                        if v == a and w == c:
                            aba_i += 1.0
                    v, w = x, y
                    x, y = a, c
                    run = 1
            if n_trans > 0:
                vol_i += 0.5 * math.exp(-run / VOLATILITY_RUN_SCALE)
            lo = hi
        stats[i, ER_COVERAGE] = cov_i
        stats[i, ER_CHANGES] = chg_i
        stats[i, ER_VOLATILITY] = vol_i
        stats[i, ER_ABA] = aba_i
        for col in range(5):
            stats[i, col] /= b
    return stats


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _fill_rarity_bits(r, ends, rare1, rare3):
    """Populate per-sample rarity bitsets (rm <= 1, rm < 3) in O(min(B, 256) * K) or O(N) RAM."""
    n, b, _ = r.shape
    if n == 0 or b == 0:
        return
    K = max(1, int(r.max()) + 1)
    if K <= _DENSE_WIDTH_LIMIT:
        block = _COUNT_BLOCK_BINS if b > _COUNT_BLOCK_BINS else b
        counts = np.zeros((block, K), np.int32)
        lo = 0
        for hi in ends:
            if hi <= lo:
                lo = hi
                continue
            for b0 in range(lo, hi, block):
                b1 = b0 + block if b0 + block < hi else hi
                width_b = b1 - b0
                for kk in range(width_b):
                    for a0 in range(K):
                        counts[kk, a0] = 0
                for i in range(n):
                    for k in range(b0, b1):
                        a = r[i, k, 0]
                        c0 = r[i, k, 1]
                        if a >= 0 and c0 >= 0:
                            kk = k - b0
                            counts[kk, a] += 1
                            counts[kk, c0] += 1
                for i in range(n):
                    for k in range(b0, b1):
                        a = r[i, k, 0]
                        c0 = r[i, k, 1]
                        if a < 0 or c0 < 0:
                            continue
                        kk = k - b0
                        if a == c0:
                            rm = counts[kk, a] - 1
                        else:
                            ca = counts[kk, a]
                            cb = counts[kk, c0]
                            rm = ca if ca < cb else cb
                        if rm <= 1:
                            rare1[i, k >> 6] |= np.uint64(1) << np.uint64(k & 63)
                        if rm < 3:
                            rare3[i, k >> 6] |= np.uint64(1) << np.uint64(k & 63)
            lo = hi
        return
    buf = np.empty(2 * n, np.int64)
    lo = 0
    for hi in ends:
        if hi <= lo:
            lo = hi
            continue
        for k in range(lo, hi):
            m = 0
            for i in range(n):
                a = r[i, k, 0]
                c0 = r[i, k, 1]
                if a >= 0 and c0 >= 0:
                    ii = np.int64(i)
                    buf[m] = (np.int64(a) << np.int64(32)) | ii
                    buf[m + 1] = (np.int64(c0) << np.int64(32)) | ii
                    m += 2
            if m == 0:
                continue
            order = np.argsort(buf[:m], kind="mergesort")
            k_word = k >> 6
            k_bit = np.uint64(1) << np.uint64(k & 63)
            s_idx = 0
            while s_idx < m:
                allele = buf[order[s_idx]] >> np.int64(32)
                e_idx = s_idx + 1
                while e_idx < m and (buf[order[e_idx]] >> np.int64(32)) == allele:
                    e_idx += 1
                run_len = e_idx - s_idx
                if run_len <= 3:
                    t = s_idx
                    while t < e_idx:
                        key_t = buf[order[t]]
                        samp = key_t & np.int64(0xFFFFFFFF)
                        t2 = t + 1
                        while t2 < e_idx and buf[order[t2]] == key_t:
                            t2 += 1
                        rm = run_len - 1 if (t2 - t) >= 2 else run_len
                        if rm <= 1:
                            rare1[samp, k_word] |= k_bit
                        if rm < 3:
                            rare3[samp, k_word] |= k_bit
                        t = t2
                s_idx = e_idx
        lo = hi


@kernel(overloads=OVERLOADS["directional.observations"], cache=True, nogil=True)
def observations(r):
    """Dense per-bin allele count table int32[B, K] (for direct observe() callers; _absence_core uses _fill_rarity_bits)."""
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


@kernel(overloads=OVERLOADS["directional._observe_into"], cache=True, nogil=True)
def _observe_into(dyads, r, ends, s, counts, stats, c, j, out):
    n, b, _ = r.shape
    local = dyads[c, j, D_INCOMPATIBLE]
    obs = dyads[c, j, D_KNOWN]
    raw = worst = longest = components = 0
    donor = child = inherit = other = donated = loss = hand = rare = rare_excess = homo = het = exposure = outside = 0
    sym = hetero = reverse = 0
    het = obs - dyads[c, j, D_DONOR_HOMO]
    lo = 0
    for hi in ends:
        x = y = u = v = trans = yres = -1
        run = conf = 0
        for k in range(lo, hi):
            a, d = r[c, k]
            m, n0 = r[j, k]
            if min(a, d, m, n0) < 0:
                continue
            a, d = np.int64(min(a, d)), np.int64(max(a, d))
            m, n0 = np.int64(min(m, n0)), np.int64(max(m, n0))
            if x >= 0:
                cchange = a != x or d != y
                dchange = m != u or n0 != v
                donor += int(dchange)
                child += int(cchange)
                if cchange and dchange:
                    good = True
                    for label in (x, y, u, v, a, d, m, n0):
                        if int(a == label) + int(d == label) - int(x == label) - int(y == label) != int(
                            m == label
                        ) + int(n0 == label) - int(u == label) - int(v == label):
                            good = False
                            break
                    inherit += int(good)
            x, y, u, v = a, d, m, n0
            l0 = a == m or a == n0
            l1 = d == m or d == n0
            m0 = m == a or m == d
            m1 = n0 == a or n0 == d
            sym += int(a == m and d == n0)
            hetero += int(m != n0)
            if not (l0 or l1):
                raw += 1
                conf += 1
                run += 1
                longest = max(longest, run)
                outside += int(m != n0)
                rmin = min(
                    counts[k, a] - int(a == d),
                    counts[k, d] - int(a == d),
                    counts[k, m] - int(m == n0),
                    counts[k, n0] - int(m == n0),
                )
                rare += int(rmin <= 1)
                rare_excess += int(rmin < 3)
                homo += int(a == d or m == n0)
            else:
                run = 0
                exposure += int(l0 != l1)
                reverse += int(m0 != m1)
                if l0 != l1 or a == d:
                    given = a if l0 else d
                    remainder = d if l0 else a
                    if trans >= 0:
                        s1 = given != trans
                        s2 = remainder != yres
                        if s1 and s2:
                            loss += 1
                            hand += int(given == yres or trans == remainder)
                        elif s1:
                            donated += 1
                        elif s2:
                            other += 1
                    trans = given
                    yres = remainder
        worst = max(worst, conf)
        components += int(conf > 0)
        lo = hi
    w = max(1, obs)
    b_safe = max(1, b)
    n_comp = len(ends)
    out[0] = obs / b_safe
    out[1] = local / b_safe
    out[2] = raw / b_safe
    out[3] = (raw - worst) / b_safe
    out[4] = components / max(1, n_comp)
    out[5] = longest / b_safe
    out[6] = het / w
    out[7] = hetero / w
    out[8] = sym / w
    out[9] = exposure / w
    out[10] = reverse / w
    out[11] = donor / w
    out[12] = child / w
    out[13] = inherit / w
    out[14] = loss / w
    out[15] = donated / w
    out[16] = other / w
    out[17] = hand / w
    out[18] = outside / b_safe
    out[19] = rare / b_safe
    out[20] = (raw - rare_excess) / b_safe
    out[21] = donor / max(1, n_comp)
    out[22] = inherit / (1.0 + donor)
    out[23] = (donor + 1.0) / (child + 1.0)
    out[24] = (raw - longest) / b_safe
    out[25] = homo / b_safe
    for l in range(5):
        out[26 + l] = s[c, l]
        out[31 + l] = stats[l]
        out[36 + l] = s[j, l]
    out[41] = 0.0
    out[42] = 0.0
    out[43] = 0.0
    out[44] = 0.0
    out[45] = n_comp / (n_comp + H_SCALE)
    out[46] = b / (b + B_SCALE)


@kernel(overloads=OVERLOADS["directional.observe"], cache=True, nogil=True)
def observe(dyads, r, ends, s, counts, stats, c, j):
    out = np.zeros(47)
    _observe_into(dyads, r, ends, s, counts, stats, c, j, out)
    return out


@kernel(overloads=OVERLOADS["directional.predict_one"], cache=True, nogil=True)
def predict_one(a, base, trees):
    return _gbdt_eval(a, base, trees)


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _pop64(v):
    v -= (v >> np.uint64(1)) & np.uint64(0x5555555555555555)
    v = (v & np.uint64(0x3333333333333333)) + ((v >> np.uint64(2)) & np.uint64(0x3333333333333333))
    v = (v + (v >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (v * np.uint64(0x0101010101010101)) >> np.uint64(56)


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _popcount_or_range(a, b, s, e):
    """Popcount of (a | b) on bit range [s, e) (s < e)."""
    ws = s >> 6
    we = (e - 1) >> 6
    bs = np.uint64(s & 63)
    be = np.uint64((e - 1) & 63)
    all1 = np.uint64(0xFFFFFFFFFFFFFFFF)
    lo_mask = all1 << bs
    hi_mask = all1 >> (np.uint64(63) - be)
    if ws == we:
        return np.int64(_pop64((a[ws] | b[ws]) & (lo_mask & hi_mask)))
    acc = np.int64(_pop64((a[ws] | b[ws]) & lo_mask))
    for w in range(ws + 1, we):
        acc += np.int64(_pop64(a[w] | b[w]))
    acc += np.int64(_pop64((a[we] | b[we]) & hi_mask))
    return acc


@kernel(overloads="i64*3, i32[3], f64[1]*3", cache=True, nogil=True)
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
        "i64*5, f64*2, i64, f64*2, i64[1], f64[1], i32[3], i32[2], f64[2], i64[1], i32[1]*2, i16[1]*2,"
        " u64[2]*2, f64[2], f64[1]*4, i32[2]*3, f64[2], f64[1]*2"
    ),
    cache=True,
    nogil=True,
)
def _absence_target_row(
    idx,
    n,
    b,
    n_comp_safe,
    b_safe,
    f45,
    f46,
    n_trees,
    base,
    uncertainty,
    active,
    cred,
    d,
    edges,
    p_edge,
    run_off,
    r_end,
    r_comp,
    r_a,
    r_b,
    rare1,
    rare3,
    s,
    stats,
    med,
    best,
    second,
    t_feat,
    t_left,
    t_right,
    t_val,
    suffix_max,
    scores,
):
    """Score one active target sample across ordered candidate rivals for ``_absence_core``."""
    ci = active[idx]
    credibility = cred[ci]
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
    feat32 = np.empty(47, np.float32)
    c_lo = run_off[ci]
    c_hi = run_off[ci + 1]
    r1_c = rare1[ci]
    r3_c = rare3[ci]
    for oi in range(nc):
        orig_pos = order[oi]
        j = np.int64(cand[orig_pos])
        log_w_j = cand_logw[orig_pos]
        local_inc = d[ci, j, D_INCOMPATIBLE]
        obs = d[ci, j, D_KNOWN]
        het = obs - d[ci, j, D_DONOR_HOMO]
        raw_cnt = 0
        worst_c = 0
        longest = 0
        components = 0
        donor = 0
        child = 0
        inherit = 0
        other = 0
        donated = 0
        loss = 0
        hand = 0
        rare = 0
        rare_excess = 0
        homo = 0
        exposure = 0
        outside = 0
        sym = 0
        hetero = 0
        reverse = 0
        r1_j = rare1[j]
        r3_j = rare3[j]
        ic = c_lo
        ij = run_off[j]
        j_hi = run_off[j + 1]
        cur_comp = -1
        x = -1
        y = -1
        u = -1
        v = -1
        trans = -1
        yres = -1
        run = 0
        conf = 0
        seg_s = 0
        while ic < c_hi and ij < j_hi:
            ec = r_end[ic]
            ej = r_end[ij]
            seg_e = ec if ec < ej else ej
            cid = r_comp[ic]
            if cid != cur_comp:
                if cur_comp >= 0:
                    if conf > worst_c:
                        worst_c = conf
                    if conf > 0:
                        components += 1
                cur_comp = cid
                x = -1
                y = -1
                u = -1
                v = -1
                trans = -1
                yres = -1
                run = 0
                conf = 0
            a = np.int64(r_a[ic])
            m = np.int64(r_a[ij])
            if a >= 0 and m >= 0:
                d0 = np.int64(r_b[ic])
                n0 = np.int64(r_b[ij])
                seg_len = seg_e - seg_s
                if x >= 0:
                    cchange = a != x or d0 != y
                    dchange = m != u or n0 != v
                    if dchange:
                        donor += 1
                    if cchange:
                        child += 1
                        if dchange:
                            p0, p1 = (a, u) if a <= u else (u, a)
                            p2, p3 = (d0, v) if d0 <= v else (v, d0)
                            if p1 > p2:
                                p1, p2 = p2, p1
                            q0, q1 = (x, m) if x <= m else (m, x)
                            q2, q3 = (y, n0) if y <= n0 else (n0, y)
                            if q1 > q2:
                                q1, q2 = q2, q1
                            if p0 == q0 and p1 == q1 and p2 == q2 and p3 == q3:
                                inherit += 1
                x, y, u, v = a, d0, m, n0
                l0 = a == m or a == n0
                l1 = d0 == m or d0 == n0
                if a == m and d0 == n0:
                    sym += seg_len
                if m != n0:
                    hetero += seg_len
                if not (l0 or l1):
                    raw_cnt += seg_len
                    conf += seg_len
                    run += seg_len
                    if run > longest:
                        longest = run
                    if m != n0:
                        outside += seg_len
                    rare += _popcount_or_range(r1_c, r1_j, seg_s, seg_e)
                    rare_excess += _popcount_or_range(r3_c, r3_j, seg_s, seg_e)
                    if a == d0 or m == n0:
                        homo += seg_len
                else:
                    run = 0
                    if l0 != l1:
                        exposure += seg_len
                    m0 = m == a or m == d0
                    m1 = n0 == a or n0 == d0
                    if m0 != m1:
                        reverse += seg_len
                    if l0 != l1 or a == d0:
                        given = a if l0 else d0
                        remainder = d0 if l0 else a
                        if trans >= 0:
                            s1 = given != trans
                            s2 = remainder != yres
                            if s1 and s2:
                                loss += 1
                                if given == yres or trans == remainder:
                                    hand += 1
                            elif s1:
                                donated += 1
                            elif s2:
                                other += 1
                        trans = given
                        yres = remainder
            seg_s = seg_e
            if ec == seg_e:
                ic += 1
            if ej == seg_e:
                ij += 1
        if cur_comp >= 0:
            if conf > worst_c:
                worst_c = conf
            if conf > 0:
                components += 1
        w = max(1, obs)
        rate_cj = (d[ci, j, D_INCOMPATIBLE] / b + 1.0 / b) / (d[ci, j, D_KNOWN] / b + 1.0 / b)
        rate_jc = (d[j, ci, D_INCOMPATIBLE] / b + 1.0 / b) / (d[j, ci, D_KNOWN] / b + 1.0 / b)
        feat32[0] = np.float32(obs / b_safe)
        feat32[1] = np.float32(local_inc / b_safe)
        feat32[2] = np.float32(raw_cnt / b_safe)
        feat32[3] = np.float32((raw_cnt - worst_c) / b_safe)
        feat32[4] = np.float32(components / n_comp_safe)
        feat32[5] = np.float32(longest / b_safe)
        feat32[6] = np.float32(het / w)
        feat32[7] = np.float32(hetero / w)
        feat32[8] = np.float32(sym / w)
        feat32[9] = np.float32(exposure / w)
        feat32[10] = np.float32(reverse / w)
        feat32[11] = np.float32(donor / w)
        feat32[12] = np.float32(child / w)
        feat32[13] = np.float32(inherit / w)
        feat32[14] = np.float32(loss / w)
        feat32[15] = np.float32(donated / w)
        feat32[16] = np.float32(other / w)
        feat32[17] = np.float32(hand / w)
        feat32[18] = np.float32(outside / b_safe)
        feat32[19] = np.float32(rare / b_safe)
        feat32[20] = np.float32((raw_cnt - rare_excess) / b_safe)
        feat32[21] = np.float32(donor / n_comp_safe)
        feat32[22] = np.float32(inherit / (1.0 + donor))
        feat32[23] = np.float32((donor + 1.0) / (child + 1.0))
        feat32[24] = np.float32((raw_cnt - longest) / b_safe)
        feat32[25] = np.float32(homo / b_safe)
        for l in range(5):
            feat32[26 + l] = np.float32(s[ci, l])
            feat32[31 + l] = np.float32(stats[l])
            feat32[36 + l] = np.float32(s[j, l])
        feat32[41] = np.float32(med[ci])
        feat32[42] = np.float32(med[j])
        feat32[43] = np.float32(second[ci] if best[ci] == rate_cj else best[ci])
        feat32[44] = np.float32(second[j] if best[j] == rate_jc else best[j])
        feat32[45] = np.float32(f45)
        feat32[46] = np.float32(f46)
        val_p = base + log_w_j
        pruned = False
        for ti in range(n_trees):
            if val_p + suffix_max[ti] + 1.0e-12 <= worst:
                pruned = True
                break
            ni = 0
            while True:
                f_id = t_feat[ti, ni]
                if f_id < 0:
                    val_p += t_val[ti, ni]
                    break
                if feat32[f_id] <= t_val[ti, ni]:
                    ni = t_left[ti, ni]
                else:
                    ni = t_right[ti, ni]
        if not pruned and val_p > worst:
            worst = val_p
    scores[ci] = max(-100.0, -worst - uncertainty + math.log(credibility))


@kernel(overloads=OVERLOADS["directional._absence_core"], cache=True, nogil=True, parallel=True)
def _absence_core(d, r, ends, edges, base, trees, s, p_edge=None):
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
    # Pre-filter active targets before building rarity bitsets and RLE so inactive
    # cohorts return immediately and prange(n_active) load-balances evenly.
    cred = np.zeros(n)
    for c in prange(n):
        ci = np.int64(c)
        if edges[ci, 0] >= 0:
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
    n_words = (b + 63) // 64
    rare1 = np.zeros((n, n_words), np.uint64)
    rare3 = np.zeros((n, n_words), np.uint64)
    _fill_rarity_bits(r, ends, rare1, rare3)
    run_off = np.zeros(n + 1, np.int64)
    for i in range(n):
        cnt = np.int64(0)
        lo = 0
        for hi in ends:
            if hi <= lo:
                lo = hi
                continue
            pa = np.int16(-2)
            pb = np.int16(-2)
            for k in range(lo, hi):
                a = r[i, k, 0]
                c0 = r[i, k, 1]
                if a < 0 or c0 < 0:
                    sa = np.int16(-1)
                    sb = np.int16(-1)
                elif a <= c0:
                    sa = a
                    sb = c0
                else:
                    sa = c0
                    sb = a
                if k == lo or sa != pa or sb != pb:
                    cnt += 1
                    pa = sa
                    pb = sb
            lo = hi
        run_off[i + 1] = run_off[i] + cnt
    tot = run_off[n]
    r_end = np.empty(tot, np.int32)
    r_comp = np.empty(tot, np.int32)
    r_a = np.empty(tot, np.int16)
    r_b = np.empty(tot, np.int16)
    for i in range(n):
        pos = run_off[i] - 1
        lo = 0
        for cid in range(len(ends)):
            hi = ends[cid]
            if hi <= lo:
                lo = hi
                continue
            pa = np.int16(-2)
            pb = np.int16(-2)
            for k in range(lo, hi):
                a = r[i, k, 0]
                c0 = r[i, k, 1]
                if a < 0 or c0 < 0:
                    sa = np.int16(-1)
                    sb = np.int16(-1)
                elif a <= c0:
                    sa = a
                    sb = c0
                else:
                    sa = c0
                    sb = a
                if k == lo or sa != pa or sb != pb:
                    pos += 1
                    r_comp[pos] = cid
                    r_a[pos] = sa
                    r_b[pos] = sb
                    pa = sa
                    pb = sb
                r_end[pos] = k + 1
            lo = hi
    n_trees = trees.shape[0]
    n_nodes = trees.shape[1]
    t_feat = np.empty((n_trees, n_nodes), np.int32)
    t_left = np.empty((n_trees, n_nodes), np.int32)
    t_right = np.empty((n_trees, n_nodes), np.int32)
    t_val = np.empty((n_trees, n_nodes), np.float64)
    suffix_max = np.zeros(n_trees + 1, np.float64)
    for ti in range(n_trees - 1, -1, -1):
        tmax = -1.0e300
        for ni in range(n_nodes):
            f_val = trees[ti, ni, 0]
            v_val = trees[ti, ni, 1]
            t_val[ti, ni] = v_val
            if f_val < 0.0:
                t_feat[ti, ni] = -1
                t_left[ti, ni] = -1
                t_right[ti, ni] = -1
                if v_val > tmax:
                    tmax = v_val
            else:
                t_feat[ti, ni] = np.int32(f_val)
                t_left[ti, ni] = np.int32(trees[ti, ni, 2])
                t_right[ti, ni] = np.int32(trees[ti, ni, 3])
        if tmax == -1.0e300:
            tmax = 0.0
        suffix_max[ti] = suffix_max[ti + 1] + tmax
    n_comp = len(ends)
    n_comp_safe = max(1, n_comp)
    b_safe = max(1, b)
    f45 = n_comp / (n_comp + H_SCALE)
    f46 = b / (b + B_SCALE)
    for idx in prange(n_active):
        _absence_target_row(
            np.int64(idx),
            n,
            b,
            n_comp_safe,
            b_safe,
            f45,
            f46,
            n_trees,
            base,
            uncertainty,
            active,
            cred,
            d,
            edges,
            p_mat,
            run_off,
            r_end,
            r_comp,
            r_a,
            r_b,
            rare1,
            rare3,
            s,
            stats,
            med,
            best,
            second,
            t_feat,
            t_left,
            t_right,
            t_val,
            suffix_max,
            scores,
        )
    return scores
