"""Panel column compression, static-donor occupancy, noise allowance, and GBDT leaf evaluation."""

import math

import numpy as np
from numba import prange

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .parameters import (
    KIND_SINGLE,
    KIND_UNRESOLVED,
    KIND_ZERO,
    X_PANEL_ERROR,
    X_SINGLE_ERROR,
)
from .parameters import (
    PANEL_MASS_SCALE as PANEL_MASS_SCALE,
)

# Exploratory ranking scales fixed before qualification, dimensionless.
PEER_ERROR_SCALE = 0.003
SINGLETON_SUPPORT_SCALE = 0.22
NAME_CONFLICT_WEIGHT = 300.0
NOISE_WEIGHT = 2.0
# Above this raw-label width, direct O(width^2) lookup tables switch to sort/radix fallbacks (A26-10).
_DENSE_WIDTH_LIMIT = 256
# Below this element count, mergesort beats 4-pass 256-bucket LSD radix counting overhead while staying O(1).
_RADIX_SORT_THRESHOLD = 256


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _radix_sort_u32_inplace(keys, scratch, counts, n):
    """Exact in-place 4-pass 8-bit LSD radix sort for non-negative 32-bit int64 keys[:n] in strict O(n)."""
    if n <= 1:
        return
    if n <= _RADIX_SORT_THRESHOLD:
        keys[:n].sort(kind="mergesort")
        return
    src = keys
    dst = scratch
    flipped = False
    for p in range(4):
        shift = np.int64(p * 8)
        for b in range(256):
            counts[b] = 0
        for i in range(n):
            counts[(src[i] >> shift) & np.int64(0xFF)] += 1
        if counts[(src[0] >> shift) & np.int64(0xFF)] == n:
            continue
        acc = np.int64(0)
        for b in range(256):
            c = counts[b]
            counts[b] = acc
            acc += c
        for i in range(n):
            v = src[i]
            d = (v >> shift) & np.int64(0xFF)
            pos = counts[d]
            dst[pos] = v
            counts[d] = pos + 1
        src, dst = dst, src
        flipped = not flipped
    if flipped:
        for i in range(n):
            keys[i] = src[i]


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _gbdt_eval(v, base, trees):
    """Evaluate a 3D decision-tree ensemble on a 1D feature vector with float32 split thresholds."""
    value = base
    for j in range(len(trees)):
        nodes = trees[j]
        t = 0
        while nodes[t, 0] >= 0.0:
            if np.float32(v[int(nodes[t, 0])]) <= nodes[t, 1]:
                t = int(nodes[t, 2])
            else:
                t = int(nodes[t, 3])
        value += nodes[t, 1]
    return value


@kernel(overloads=OVERLOADS["preprocessing.boundaries"], cache=True, nogil=True)
def boundaries(z, raw, sizes):
    """Count consecutive identical observed columns once within a trajectory component.

    Requires ``z`` (local classes) to be a per-bin function of ``raw`` trajectories: at any bin,
    identical observed ``raw`` labels must map to the same ``z`` label (raises ValueError otherwise).
    """
    n, b, _ = raw.shape
    positions = np.zeros(b, np.bool_)
    lens = np.zeros(len(sizes), np.int64)
    if n == 0 or b == 0:
        return positions, lens
    width = max(1, int(raw.max()) + 1)
    if width <= _DENSE_WIDTH_LIMIT:
        old = np.full(width, -1, np.int64)
        new = np.empty_like(old)
        first = 0
        for part, length in enumerate(sizes):
            for t in range(first, first + length):
                change = t == first
                new.fill(-1)
                for i in range(n):
                    a, p = raw[i, t]
                    if a < 0 or p < 0:
                        a = p = -1
                    if not change:
                        g, j = raw[i, t - 1]
                        if g < 0 or j < 0:
                            g = j = -1
                        if min(g, j) != min(a, p) or max(g, j) != max(a, p):
                            change = True
                    if a >= 0:
                        za = z[i, t, 0]
                        zp = z[i, t, 1]
                        if za < 0 or zp < 0:
                            raise ValueError("local labels and raw trajectories must have matching missingness")
                        if new[a] >= 0 and new[a] != za:
                            raise ValueError("local labels must be a per-bin function of raw trajectories")
                        new[a] = za
                        if new[p] >= 0 and new[p] != zp:
                            raise ValueError("local labels must be a per-bin function of raw trajectories")
                        new[p] = zp
                if not change:
                    for a in range(width):
                        if new[a] < 0:
                            continue
                        for j in range(a):
                            if new[j] >= 0 and (old[a] == old[j]) != (new[a] == new[j]):
                                change = True
                                break
                        if change:
                            break
                if change:
                    positions[t] = True
                    lens[part] += 1
                old, new = new, old
            first += length
        return positions, lens
    # Sort-based sparse fallback when raw-label width exceeds _DENSE_WIDTH_LIMIT (O(N) RAM, O(B N log N) time).
    cur_keys = np.empty(2 * n, np.int64)
    prev_z = np.empty(2 * n, np.int64)
    cur_z = np.empty(2 * n, np.int64)
    pair_buf = np.empty(2 * n, np.int64)
    first = 0
    for part, length in enumerate(sizes):
        for t in range(first, first + length):
            change = t == first
            cnt = 0
            for i in range(n):
                a, p = raw[i, t]
                if a < 0 or p < 0:
                    a = p = -1
                if not change:
                    g, j = raw[i, t - 1]
                    if g < 0 or j < 0:
                        g = j = -1
                    if min(g, j) != min(a, p) or max(g, j) != max(a, p):
                        change = True
                if a >= 0:
                    za = z[i, t, 0]
                    zp = z[i, t, 1]
                    if za < 0 or zp < 0:
                        raise ValueError("local labels and raw trajectories must have matching missingness")
                    cur_keys[cnt] = (np.int64(a) << 16) | np.int64(za)
                    cnt += 1
                    cur_keys[cnt] = (np.int64(p) << 16) | np.int64(zp)
                    cnt += 1
            m = 0
            if cnt > 0:
                cur_keys[:cnt].sort(kind="mergesort")
                prev_r = np.int64(-1)
                prev_loc = np.int64(-1)
                for idx in range(cnt):
                    key = cur_keys[idx]
                    r_lbl = key >> 16
                    loc_lbl = key & np.int64(0xFFFF)
                    if r_lbl == prev_r:
                        if loc_lbl != prev_loc:
                            raise ValueError("local labels must be a per-bin function of raw trajectories")
                    else:
                        cur_z[m] = loc_lbl
                        m += 1
                        prev_r = r_lbl
                        prev_loc = loc_lbl
            if not change and m > 1:
                for u in range(m):
                    pair_buf[u] = (prev_z[u] << 16) | cur_z[u]
                pair_buf[:m].sort(kind="mergesort")
                for u in range(1, m):
                    if (pair_buf[u] >> 16) == (pair_buf[u - 1] >> 16) and (
                        (pair_buf[u] & np.int64(0xFFFF)) != (pair_buf[u - 1] & np.int64(0xFFFF))
                    ):
                        change = True
                        break
                if not change:
                    for u in range(m):
                        pair_buf[u] = (cur_z[u] << 16) | prev_z[u]
                    pair_buf[:m].sort(kind="mergesort")
                    for u in range(1, m):
                        if (pair_buf[u] >> 16) == (pair_buf[u - 1] >> 16) and (
                            (pair_buf[u] & np.int64(0xFFFF)) != (pair_buf[u - 1] & np.int64(0xFFFF))
                        ):
                            change = True
                            break
            if change:
                positions[t] = True
                lens[part] += 1
            prev_z, cur_z = cur_z, prev_z
        first += length
    return positions, lens


def reduced(z, raw, sizes):
    sizes = np.asarray(sizes, dtype=np.int64)
    sizes = np.ascontiguousarray(sizes[sizes > 0], dtype=np.int64)
    if z.shape[0] == 0 or z.shape[1] == 0 or len(sizes) == 0:
        return np.ascontiguousarray(z[:, :0]), np.ascontiguousarray(raw[:, :0]), np.empty(0, dtype=np.int64)
    keep, lens = boundaries(z, raw, sizes)
    return np.ascontiguousarray(z[:, keep]), np.ascontiguousarray(raw[:, keep]), lens


@kernel(overloads=OVERLOADS["preprocessing.occupancy"], cache=True, nogil=True, parallel=True)
def occupancy(raw, ends):
    """Soft evidence that intact source copies recur in the observed panel."""
    n, b, _ = raw.shape
    n_comp = len(ends)
    if b == 0 or n == 0 or n_comp == 0:
        return np.zeros(n), np.zeros(n)
    width = max(int(raw.max()) + 1, 1)
    dense = width <= _DENSE_WIDTH_LIMIT
    max_len = 0
    lo = 0
    for ci in range(n_comp):
        end = ends[ci]
        span = end - lo
        if span > max_len:
            max_len = span
        lo = end
    modes_all = np.empty((n_comp, n, 2), np.int32)
    used = np.zeros(n)
    dev = np.zeros(n)
    n_chunks = 1 if n < 16 else 16
    w2 = width * width
    touch_cap = max_len if max_len < w2 else w2
    if touch_cap < 1:
        touch_cap = 1
    for ch in prange(n_chunks):
        i_lo = (ch * n) // n_chunks
        i_hi = ((ch + 1) * n) // n_chunks
        if dense:
            counts = np.zeros(w2, np.int32)
            touched = np.empty(touch_cap, np.int32)
            keys = np.empty(0, np.int64)
            scratch = np.empty(0, np.int64)
            r_counts = np.empty(0, np.int64)
        else:
            counts = np.empty(0, np.int32)
            touched = np.empty(0, np.int32)
            keys = np.empty(max(1, max_len), np.int64)
            scratch = np.empty(max(1, max_len), np.int64)
            r_counts = np.empty(256, np.int64)
        for i in range(i_lo, i_hi):
            u_acc = 0.0
            d_acc = 0.0
            first = 0
            for ci in range(n_comp):
                end = ends[ci]
                total = 0
                hi = 0
                top = np.int64(-1)
                if dense:
                    n_touched = 0
                    for j in range(first, end):
                        u = raw[i, j, 0]
                        v = raw[i, j, 1]
                        if u < 0 or v < 0:
                            continue
                        lo_v = u if u <= v else v
                        hi_v = v if u <= v else u
                        key = lo_v * width + hi_v
                        total += 1
                        c_new = counts[key] + np.int32(1)
                        counts[key] = c_new
                        if c_new == 1:
                            touched[n_touched] = np.int32(key)
                            n_touched += 1
                        if c_new > hi:
                            hi = int(c_new)
                            top = key
                        elif c_new == hi:
                            top = -1
                    for tk in range(n_touched):
                        counts[touched[tk]] = 0
                    if total == 0:
                        modes_all[ci, i, 0] = -2
                        modes_all[ci, i, 1] = -1
                    elif top >= 0:
                        modes_all[ci, i, 0] = top // width
                        modes_all[ci, i, 1] = top % width
                    else:
                        modes_all[ci, i, 0] = -1
                        modes_all[ci, i, 1] = -1
                else:
                    for j in range(first, end):
                        u = raw[i, j, 0]
                        v = raw[i, j, 1]
                        if u < 0 or v < 0:
                            continue
                        lo_lbl = u if u <= v else v
                        hi_lbl = v if u <= v else u
                        keys[total] = (np.int64(lo_lbl) << 16) | np.int64(hi_lbl)
                        total += 1
                    if total > 0:
                        _radix_sort_u32_inplace(keys, scratch, r_counts, total)
                        run_start = 0
                        while run_start < total:
                            cur = keys[run_start]
                            run_end = run_start + 1
                            while run_end < total and keys[run_end] == cur:
                                run_end += 1
                            cnt = run_end - run_start
                            if cnt > hi:
                                hi = cnt
                                top = cur
                            elif cnt == hi:
                                top = np.int64(-1)
                            run_start = run_end
                    if total == 0:
                        modes_all[ci, i, 0] = -2
                        modes_all[ci, i, 1] = -1
                    elif top >= 0:
                        modes_all[ci, i, 0] = top >> 16
                        modes_all[ci, i, 1] = top & np.int64(0xFFFF)
                    else:
                        modes_all[ci, i, 0] = -1
                        modes_all[ci, i, 1] = -1
                u_acc += total
                d_acc += total - hi
                first = end
            used[i] = u_acc
            dev[i] = d_acc
    together = np.zeros((n, n))
    available = np.zeros((n, n))
    for i in prange(n):
        first = 0
        for ci in range(n_comp):
            end = ends[ci]
            span = end - first
            first = end
            a = modes_all[ci, i, 0]
            if a == -2:
                continue
            b0 = modes_all[ci, i, 1]
            for j in range(i + 1):
                p = modes_all[ci, j, 0]
                if p == -2:
                    continue
                q = modes_all[ci, j, 1]
                available[i, j] += span
                same = (a == b0) if j == i else (a == p or a == q or b0 == p or b0 == q)
                if same or a < 0 or p < 0:
                    together[i, j] += span
    flat = used / b * np.exp(-25 * dev / np.maximum(used, 1.0))
    reuse = np.zeros(n)
    for i in prange(n):
        ii = np.int64(i)
        best_r = 0.0
        fi = flat[ii]
        for j in range(n):
            r_idx = ii if ii >= j else j
            c_idx = j if ii >= j else ii
            w = fi if ii == j else fi * flat[j]
            val = w * (together[r_idx, c_idx] / max(available[r_idx, c_idx], 1.0)) ** 4
            if val > best_r:
                best_r = val
        reuse[ii] = best_r
    return flat, reuse


@kernel(overloads=OVERLOADS["preprocessing.account_for_noise"], cache=True, nogil=True)
def account_for_noise(x, scores, kind, edges, risks, budget):
    """Remove weak complete singleton claims after post-graph assembly has settled.

    The normalized mean includes other plausible singles, even when withheld. It is a proxy
    for the opportunity to observe single parents, not an inferred family assignment.
    Withdrawing a singleton also removes any dependent M0 claim on its named parent whose
    reverse-direction exclusion relied on that edge; ``_assessment_core`` subsequently
    re-evaluates any affected KIND_PARTIAL parent under the updated graph. Never add a call
    or modify an M2 claim.
    """
    n = len(x)
    denom = max(1, n - 1)
    has_single = False
    for i in range(n):
        if kind[i] == KIND_SINGLE:
            has_single = True
            break
    if not has_single:
        return
    total_support = 0.0
    for j in range(n):
        total_support += min(1.0, (scores[j, 2] / SINGLETON_SUPPORT_SCALE) ** 3)
    finite_total = math.isfinite(total_support)
    for i in range(n):
        if kind[i] != KIND_SINGLE:
            continue
        own = min(1.0, (scores[i, 2] / SINGLETON_SUPPORT_SCALE) ** 3)
        if finite_total and math.isfinite(own):
            support = (total_support - own) / denom
        else:
            support = 0.0
            for j in range(n):
                if j != i:
                    support += min(1.0, (scores[j, 2] / SINGLETON_SUPPORT_SCALE) ** 3)
            support /= denom
        peer = x[i, X_PANEL_ERROR] / PEER_ERROR_SCALE
        exposure = support / PANEL_MASS_SCALE
        extra = NOISE_WEIGHT * peer**2 / (1.0 + exposure**2) + NAME_CONFLICT_WEIGHT * x[i, X_SINGLE_ERROR]
        # The cap prevents exponent overflow. Even the smallest fitted positive
        # estimate is above one after this amplification.
        risks[i, KIND_SINGLE] = min(1.0, risks[i, KIND_SINGLE] * math.exp(min(40.0, extra)))
        if risks[i, KIND_SINGLE] > budget:
            p0 = edges[i, 0]
            edges[i, 0] = -1
            kind[i] = KIND_UNRESOLVED
            if p0 >= 0 and kind[p0] == KIND_ZERO:
                kind[p0] = KIND_UNRESOLVED
