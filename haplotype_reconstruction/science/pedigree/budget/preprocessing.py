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


# Compact cubic transitions span half the nearest distinct split gap.
# Include the zero and unit reference points to protect features with mass there.
_GBDT_SOFT_SCALE_FRACTION = 0.25
_GBDT_SOFT_SINGLE_FRACTION = 1.0e-3
# Zero and one are also discrete event indicators. Limit their one-sided
# transition to one unit of the training input precision at unit scale.
_GBDT_ATOM_WIDTH = float(np.finfo(np.float32).eps)


@kernel(overloads="f64[3]", cache=True, nogil=True)
def _gbdt_inv_scales(trees):
    """Derive per-node soft-split inverse scales (1 / tau) from the tree ensemble."""
    n_trees = trees.shape[0]
    n_nodes = trees.shape[1]
    inv_tau = np.zeros((n_trees, n_nodes), np.float64)
    max_f = np.int64(-1)
    n_int = np.int64(0)
    for ti in range(n_trees):
        for ni in range(n_nodes):
            f = np.int64(trees[ti, ni, 0])
            if f >= 0:
                if f > max_f:
                    max_f = f
                n_int += 1
    if max_f < 0 or n_int == 0:
        return inv_tau
    n_feat = max_f + 1
    counts = np.zeros(n_feat, np.int64)
    for ti in range(n_trees):
        for ni in range(n_nodes):
            f = np.int64(trees[ti, ni, 0])
            if f >= 0:
                counts[f] += 1
    offsets = np.zeros(n_feat + 1, np.int64)
    for f in range(n_feat):
        offsets[f + 1] = offsets[f] + counts[f]
    vals = np.empty(n_int, np.float64)
    pos = offsets[:-1].copy()
    for ti in range(n_trees):
        for ni in range(n_nodes):
            f = np.int64(trees[ti, ni, 0])
            if f >= 0:
                p = pos[f]
                vals[p] = trees[ti, ni, 1]
                pos[f] = p + 1
    uniq = np.empty(n_int, np.float64)
    u_off = np.zeros(n_feat + 1, np.int64)
    u_pos = np.int64(0)
    for f in range(n_feat):
        lo = offsets[f]
        hi = offsets[f + 1]
        u_off[f] = u_pos
        if hi <= lo:
            continue
        seg = vals[lo:hi]
        seg.sort(kind="mergesort")
        prev = seg[0]
        uniq[u_pos] = prev
        u_pos += 1
        for k in range(1, hi - lo):
            cur = seg[k]
            if cur > prev:
                uniq[u_pos] = cur
                u_pos += 1
                prev = cur
    u_off[n_feat] = u_pos
    for ti in range(n_trees):
        for ni in range(n_nodes):
            f = np.int64(trees[ti, ni, 0])
            if f < 0:
                continue
            t = trees[ti, ni, 1]
            ulo = u_off[f]
            uhi = u_off[f + 1]
            m = uhi - ulo
            if m <= 1:
                base_s = abs(t)
                if base_s == 0.0:
                    base_s = 1.0
                tau = _GBDT_SOFT_SINGLE_FRACTION * base_s
            else:
                lo_i = np.int64(0)
                hi_i = m - 1
                while lo_i < hi_i:
                    mid = (lo_i + hi_i) // 2
                    if uniq[ulo + mid] < t:
                        lo_i = mid + 1
                    else:
                        hi_i = mid
                k = lo_i
                if k == 0:
                    gap = uniq[ulo + 1] - uniq[ulo]
                elif k >= m - 1:
                    gap = uniq[uhi - 1] - uniq[uhi - 2]
                else:
                    gap = min(uniq[ulo + k + 1] - t, t - uniq[ulo + k - 1])
                tau = _GBDT_SOFT_SCALE_FRACTION * gap
            if t != 0.0:
                tau = min(tau, _GBDT_SOFT_SCALE_FRACTION * abs(t))
            if t != 1.0:
                tau = min(tau, _GBDT_SOFT_SCALE_FRACTION * abs(t - 1.0))
            if t == 0.0 or t == 1.0:
                tau = min(tau, _GBDT_ATOM_WIDTH)
            if tau < 1.0e-300:
                tau = 1.0e-300
            inv_tau[ti, ni] = 1.0 / tau
    return inv_tau


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _tree_prediction(v, trees, inv_tau, ti, stack, mass):
    """Propagate mass down one tree. Only a split inside its transition
    visits both children. The stack fits even an unbalanced binary tree.

    At zero and one, exact equality often represents a discrete event,
    e.g. no discordances. Start the smooth transition there, retaining the
    trained <= branch at equality. All other splits centre on the cut.
    """
    stack[0] = 0
    mass[0] = 1.0
    top = 1
    result = 0.0
    while top:
        top -= 1
        ni = stack[top]
        weight = mass[top]
        f = int(trees[ti, ni, 0])
        threshold = trees[ti, ni, 1]
        if f < 0:
            result += weight * threshold
            continue
        z = (v[f] - threshold) * inv_tau[ti, ni]
        x = z if threshold == 0.0 or threshold == 1.0 else 0.5 * (z + 1.0)
        if x <= 0.0:
            stack[top] = int(trees[ti, ni, 2])
        elif x >= 1.0 or math.isnan(x):  # Trained <= test routes missing values right.
            stack[top] = int(trees[ti, ni, 3])
        else:
            right = x * x * (3.0 - 2.0 * x)
            stack[top] = int(trees[ti, ni, 3])
            mass[top] = weight * right
            top += 1
            stack[top] = int(trees[ti, ni, 2])
            mass[top] = weight * (1.0 - right)
        top += 1
    return result


@kernel(overloads="f64[1], f64, f64[3], f64[2]", cache=True, nogil=True)
def _gbdt_eval_scaled(v, base, trees, inv_tau):
    """Evaluate the ensemble in tree order with one shared traversal stack."""
    stack = np.empty(trees.shape[1], np.int32)
    mass = np.empty(trees.shape[1], np.float64)
    value = base
    for ti in range(trees.shape[0]):
        value += _tree_prediction(v, trees, inv_tau, ti, stack, mass)
    return value


@kernel(overloads="f64[1], f64, f64[3]", cache=True, nogil=True)
def _gbdt_eval(v, base, trees):
    """Evaluate a 3D decision-tree ensemble on a 1D feature vector with float64 soft splits."""
    inv_tau = _gbdt_inv_scales(trees)
    return _gbdt_eval_scaled(v, base, trees, inv_tau)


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


def reduced_weights(z, raw, sizes):
    """Deduplicate identical consecutive columns while returning exact run-length column weights (D09-01)."""
    sizes = np.asarray(sizes, dtype=np.int64)
    sizes = np.ascontiguousarray(sizes[sizes > 0], dtype=np.int64)
    if z.shape[0] == 0 or z.shape[1] == 0 or len(sizes) == 0:
        return (
            np.ascontiguousarray(z[:, :0]),
            np.ascontiguousarray(raw[:, :0]),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )
    keep, lens = boundaries(z, raw, sizes)
    kept_idx = np.flatnonzero(keep)
    b = z.shape[1]
    weights = np.empty(len(kept_idx), dtype=np.int64)
    if len(kept_idx) > 0:
        weights[:-1] = np.diff(kept_idx)
        weights[-1] = b - kept_idx[-1]
    return np.ascontiguousarray(z[:, keep]), np.ascontiguousarray(raw[:, keep]), lens, weights


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _sorted_sparse_dot(k1, v1, lo1, hi1, k2, v2, lo2, hi2):
    """Dot product of two sorted sparse (key, value) segments in O(len1 + len2)."""
    acc = 0.0
    i = lo1
    j = lo2
    while i < hi1 and j < hi2:
        a = k1[i]
        b = k2[j]
        if a == b:
            acc += v1[i] * v2[j]
            i += 1
            j += 1
        elif a < b:
            i += 1
        else:
            j += 1
    return acc


@kernel(overloads=OVERLOADS["preprocessing.occupancy"], cache=True, nogil=True, parallel=True)
def occupancy(raw, ends):
    """Soft evidence that intact source copies recur in the observed panel.

    Per component, computes the exact distributional allele-sharing overlap
    ``Pr({a, b} intersect {p, q} != empty)`` between each pair's empirical diploid
    genotype distributions (and homozygous fraction on the diagonal), eliminating
    modal-tie wildcard and mode-swap cliffs while matching exact flat-donor overlap.
    """
    n, b, _ = raw.shape
    n_comp = len(ends)
    if b == 0 or n == 0 or n_comp == 0:
        return np.zeros(n), np.zeros(n)
    used = np.zeros(n)
    dev = np.zeros(n)
    together = np.zeros((n, n))
    available = np.zeros((n, n))
    first = 0
    for ci in range(n_comp):
        end = ends[ci]
        span = end - first
        if span <= 0:
            first = end
            continue
        has_obs = np.zeros(n, np.bool_)
        self_ov = np.zeros(n, np.float64)
        n_al = np.zeros(n, np.int64)
        n_het = np.zeros(n, np.int64)
        # First pass per component: compute flat stats (used, dev), self-homozygosity,
        # and exact sparse allele/het-genotype sizes per sample in parallel.
        for i in prange(n):
            total = 0
            hom_cnt = 0
            first_key = np.int64(-1)
            all_same = True
            for j in range(first, end):
                u = raw[i, j, 0]
                v = raw[i, j, 1]
                if u < 0 or v < 0:
                    continue
                lo_l = u if u <= v else v
                hi_l = v if u <= v else u
                key = (np.int64(lo_l) << np.int64(16)) | np.int64(hi_l)
                if total == 0:
                    first_key = key
                elif key != first_key:
                    all_same = False
                if lo_l == hi_l:
                    hom_cnt += 1
                total += 1
            if total == 0:
                continue
            has_obs[i] = True
            used[i] += total
            self_ov[i] = hom_cnt / total
            if all_same:
                lo_l = first_key >> np.int64(16)
                hi_l = first_key & np.int64(0xFFFF)
                if lo_l == hi_l:
                    n_al[i] = 1
                    n_het[i] = 0
                else:
                    n_al[i] = 2
                    n_het[i] = 1
                continue
            keys = np.empty(total, np.int64)
            scratch = np.empty(total, np.int64)
            r_counts = np.empty(256, np.int64)
            pos = 0
            for j in range(first, end):
                u = raw[i, j, 0]
                v = raw[i, j, 1]
                if u < 0 or v < 0:
                    continue
                lo_l = u if u <= v else v
                hi_l = v if u <= v else u
                keys[pos] = (np.int64(lo_l) << np.int64(16)) | np.int64(hi_l)
                pos += 1
            _radix_sort_u32_inplace(keys, scratch, r_counts, total)
            hi_cnt = 0
            het_u = 0
            al_raw = np.empty(2 * total, np.int64)
            al_n = 0
            rs = 0
            while rs < total:
                cur = keys[rs]
                re = rs + 1
                while re < total and keys[re] == cur:
                    re += 1
                cnt = re - rs
                if cnt > hi_cnt:
                    hi_cnt = cnt
                lo_l = cur >> np.int64(16)
                hi_l = cur & np.int64(0xFFFF)
                al_raw[al_n] = lo_l
                al_n += 1
                if lo_l != hi_l:
                    het_u += 1
                    al_raw[al_n] = hi_l
                    al_n += 1
                rs = re
            dev[i] += total - hi_cnt
            al_raw[:al_n].sort(kind="mergesort")
            al_u = 1
            for k in range(1, al_n):
                if al_raw[k] != al_raw[k - 1]:
                    al_u += 1
            n_al[i] = al_u
            n_het[i] = het_u
        al_off = np.zeros(n + 1, np.int64)
        het_off = np.zeros(n + 1, np.int64)
        for i in range(n):
            al_off[i + 1] = al_off[i] + n_al[i]
            het_off[i + 1] = het_off[i] + n_het[i]
        al_keys = np.empty(al_off[n], np.int64)
        al_vals = np.empty(al_off[n], np.float64)
        het_keys = np.empty(het_off[n], np.int64)
        het_vals = np.empty(het_off[n], np.float64)
        # Second pass: populate sorted sparse allele and het-genotype probability lists.
        for i in prange(n):
            if not has_obs[i]:
                continue
            a_lo = al_off[i]
            h_lo = het_off[i]
            total = 0
            first_key = np.int64(-1)
            all_same = True
            for j in range(first, end):
                u = raw[i, j, 0]
                v = raw[i, j, 1]
                if u < 0 or v < 0:
                    continue
                lo_l = u if u <= v else v
                hi_l = v if u <= v else u
                key = (np.int64(lo_l) << np.int64(16)) | np.int64(hi_l)
                if total == 0:
                    first_key = key
                elif key != first_key:
                    all_same = False
                total += 1
            if all_same:
                lo_l = first_key >> np.int64(16)
                hi_l = first_key & np.int64(0xFFFF)
                al_keys[a_lo] = lo_l
                al_vals[a_lo] = 1.0
                if lo_l != hi_l:
                    al_keys[a_lo + 1] = hi_l
                    al_vals[a_lo + 1] = 1.0
                    het_keys[h_lo] = first_key
                    het_vals[h_lo] = 1.0
                continue
            keys = np.empty(total, np.int64)
            scratch = np.empty(total, np.int64)
            r_counts = np.empty(256, np.int64)
            pos = 0
            for j in range(first, end):
                u = raw[i, j, 0]
                v = raw[i, j, 1]
                if u < 0 or v < 0:
                    continue
                lo_l = u if u <= v else v
                hi_l = v if u <= v else u
                keys[pos] = (np.int64(lo_l) << np.int64(16)) | np.int64(hi_l)
                pos += 1
            _radix_sort_u32_inplace(keys, scratch, r_counts, total)
            inv_tot = 1.0 / total
            al_pairs = np.empty(2 * total, np.int64)
            al_cnts = np.empty(2 * total, np.int64)
            al_n = 0
            h_pos = h_lo
            rs = 0
            while rs < total:
                cur = keys[rs]
                re = rs + 1
                while re < total and keys[re] == cur:
                    re += 1
                cnt = re - rs
                lo_l = cur >> np.int64(16)
                hi_l = cur & np.int64(0xFFFF)
                al_pairs[al_n] = lo_l
                al_cnts[al_n] = cnt
                al_n += 1
                if lo_l != hi_l:
                    het_keys[h_pos] = cur
                    het_vals[h_pos] = cnt * inv_tot
                    h_pos += 1
                    al_pairs[al_n] = hi_l
                    al_cnts[al_n] = cnt
                    al_n += 1
                rs = re
            # Pack (allele << 32) | cnt to sort by allele while preserving count in one pass.
            packed = np.empty(al_n, np.int64)
            for k in range(al_n):
                packed[k] = (al_pairs[k] << np.int64(32)) | al_cnts[k]
            packed.sort(kind="mergesort")
            a_pos = a_lo
            k = 0
            while k < al_n:
                cur_a = packed[k] >> np.int64(32)
                c_sum = packed[k] & np.int64(0xFFFFFFFF)
                k += 1
                while k < al_n and (packed[k] >> np.int64(32)) == cur_a:
                    c_sum += packed[k] & np.int64(0xFFFFFFFF)
                    k += 1
                al_keys[a_pos] = cur_a
                al_vals[a_pos] = c_sum * inv_tot
                a_pos += 1
        # Third pass: accumulate exact distributional allele-sharing overlap into lower triangle.
        for i in prange(n):
            if not has_obs[i]:
                continue
            a_lo_i = al_off[i]
            a_hi_i = al_off[i + 1]
            h_lo_i = het_off[i]
            h_hi_i = het_off[i + 1]
            available[i, i] += span
            together[i, i] += span * self_ov[i]
            for j in range(i):
                if not has_obs[j]:
                    continue
                available[i, j] += span
                ov = _sorted_sparse_dot(
                    al_keys, al_vals, a_lo_i, a_hi_i, al_keys, al_vals, al_off[j], al_off[j + 1]
                ) - _sorted_sparse_dot(
                    het_keys, het_vals, h_lo_i, h_hi_i, het_keys, het_vals, het_off[j], het_off[j + 1]
                )
                if ov < 0.0:
                    ov = 0.0
                elif ov > 1.0:
                    ov = 1.0
                together[i, j] += span * ov
        first = end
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
