"""Apply the observed-allele-depth model and validate normalized genotype likelihoods."""

import math

import numpy as np
from numba import prange

from haplotype_reconstruction.core.kernels import kernel

from .parameters import ROW_SUM_TOLERANCE as _ROW_SUM_TOLERANCE

COMPACT_GRID_MAX = 64
_HET_PREFIX_CAP = 256


@kernel(overloads="f64, f64, i64", cache=True, nogil=True)
def _het_prefix_3(het_s, het_inv, limit):
    """3-row beta-binomial log-ratio prefix up to ``limit`` (empty when binomial or degenerate)."""
    if het_inv <= 0.0 or limit <= 0 or het_s <= 0.0 or het_s >= 1.0:
        return np.zeros((3, 1), np.float64)
    out = np.zeros((3, limit + 1), np.float64)
    one_minus = 1.0 - het_s
    for k in range(limit):
        out[0, k + 1] = out[0, k] + math.log(het_s + k * het_inv)
        out[1, k + 1] = out[1, k] + math.log(one_minus + k * het_inv)
        out[2, k + 1] = out[2, k] + math.log(1.0 + k * het_inv)
    return out


@kernel(overloads="f64*10, f64[2], i64*4", cache=True, inline="always", nogil=True)
def _cell_probs_fast(
    le, l1e, lh, l1h, het_s, het_inv, kappa, lg_a, lg_b, lg_k, het_pref, pref_limit, alt, ref, depth
):
    """Normalised P(reads | g = 0, 1, 2) using closed-form binomial homozygotes and O(1) heterozygote kernel."""
    l0 = (0.0 if alt == 0 else alt * le) + (0.0 if ref == 0 else ref * l1e)
    l2 = (0.0 if ref == 0 else ref * le) + (0.0 if alt == 0 else alt * l1e)
    if het_inv <= 0.0 or het_s <= 0.0 or het_s >= 1.0:
        l1 = (0.0 if alt == 0 else alt * lh) + (0.0 if ref == 0 else ref * l1h)
    elif depth <= pref_limit:
        l1 = het_pref[0, alt] + het_pref[1, ref] - het_pref[2, depth]
    elif het_inv >= 1e-5:
        l1 = (
            (math.lgamma(het_s * kappa + alt) - lg_a)
            + (math.lgamma((1.0 - het_s) * kappa + ref) - lg_b)
            - (math.lgamma(kappa + depth) - lg_k)
        )
    else:
        one_minus = 1.0 - het_s
        a_hi = alt if alt < pref_limit else pref_limit
        r_hi = ref if ref < pref_limit else pref_limit
        acc = het_pref[0, a_hi] + het_pref[1, r_hi] - het_pref[2, pref_limit]
        for k in range(pref_limit, alt):
            acc += math.log(het_s + k * het_inv)
        for k in range(pref_limit, ref):
            acc += math.log(one_minus + k * het_inv)
        for k in range(pref_limit, depth):
            acc -= math.log(1.0 + k * het_inv)
        l1 = acc
    high = max(l0, l1, l2)
    p0 = math.exp(l0 - high)
    p1 = math.exp(l1 - high)
    p2 = math.exp(l2 - high)
    total = p0 + p1 + p2
    return p0 / total, p1 / total, p2 / total


@kernel(overloads="i32[3]:?, f64[1], f64[1], f64, i64, f64[3]", cache=True, nogil=True, parallel=True)
def likelihoods_into(counts, error, heterozygote, het_inverse, lookup_depth, out):
    """Apply the read model with closed-form binomial kernels and bounded 3-row beta-binomial prefix."""
    n, length = counts.shape[:2]
    third = 1.0 / 3.0
    for sample in prange(n):
        deepest = 0
        for site in range(length):
            depth = int(counts[sample, site, 0]) + int(counts[sample, site, 1])
            if depth > deepest:
                deepest = depth
        cap = min(lookup_depth, deepest)
        e_s = error[sample]
        h_s = heterozygote[sample]
        le = -np.inf if e_s == 0.0 else math.log(e_s)
        l1e = -np.inf if e_s == 1.0 else math.log(1.0 - e_s)
        lh = -np.inf if h_s == 0.0 else math.log(h_s)
        l1h = -np.inf if h_s == 1.0 else math.log(1.0 - h_s)
        use_bb = het_inverse > 0.0 and 0.0 < h_s < 1.0
        pref_limit = min(deepest, max(cap, _HET_PREFIX_CAP)) if use_bb else 0
        het_pref = _het_prefix_3(h_s, het_inverse if use_bb else 0.0, pref_limit)
        kappa = (1.0 / het_inverse) if use_bb else 0.0
        lg_a = math.lgamma(h_s * kappa) if (use_bb and het_inverse >= 1e-5) else 0.0
        lg_b = math.lgamma((1.0 - h_s) * kappa) if (use_bb and het_inverse >= 1e-5) else 0.0
        lg_k = math.lgamma(kappa) if (use_bb and het_inverse >= 1e-5) else 0.0
        if cap > 0 and length >= ((cap + 1) * (cap + 2)) // 2:
            table = np.empty((cap + 1, cap + 1, 3), np.float64)
            table[0, 0, :] = third
            for depth in range(1, cap + 1):
                for alt in range(depth + 1):
                    table[depth, alt, 0], table[depth, alt, 1], table[depth, alt, 2] = _cell_probs_fast(
                        le, l1e, lh, l1h, h_s, het_inverse, kappa, lg_a, lg_b, lg_k,
                        het_pref, pref_limit, alt, depth - alt, depth,
                    )
            for site in range(length):
                ref = int(counts[sample, site, 0])
                alt = int(counts[sample, site, 1])
                depth = ref + alt
                if depth <= cap:
                    for genotype in range(3):
                        out[sample, site, genotype] = table[depth, alt, genotype]
                else:
                    out[sample, site, 0], out[sample, site, 1], out[sample, site, 2] = _cell_probs_fast(
                        le, l1e, lh, l1h, h_s, het_inverse, kappa, lg_a, lg_b, lg_k,
                        het_pref, pref_limit, alt, ref, depth,
                    )
        else:
            for site in range(length):
                ref = int(counts[sample, site, 0])
                alt = int(counts[sample, site, 1])
                depth = ref + alt
                if depth == 0:
                    out[sample, site, 0] = third
                    out[sample, site, 1] = third
                    out[sample, site, 2] = third
                else:
                    out[sample, site, 0], out[sample, site, 1], out[sample, site, 2] = _cell_probs_fast(
                        le, l1e, lh, l1h, h_s, het_inverse, kappa, lg_a, lg_b, lg_k,
                        het_pref, pref_limit, alt, ref, depth,
                    )


@kernel(overloads="i32[3]:?, f64[1], f64[1], f64, i64", cache=True, nogil=True)
def likelihoods_by_sample(counts, error, heterozygote, het_inverse, lookup_depth):
    """Allocate the dense result, then fill it with likelihoods_into."""
    n, length = counts.shape[:2]
    out = np.empty((n, length, 3), np.float64)
    likelihoods_into(counts, error, heterozygote, het_inverse, lookup_depth, out)
    return out


@kernel(overloads="f64[3], i32[3]:?, f64", cache=True, parallel=True, nogil=True)
def _invalid_likelihood_cells(likelihoods, counts, tolerance):
    """Cells whose likelihoods are not finite, negative, not normalised, or not 1/3 at zero depth."""
    n, length = likelihoods.shape[:2]
    bad = np.zeros(n, np.int64)
    third = 1.0 / 3.0
    for sample in prange(n):
        for site in range(length):
            p0, p1, p2 = likelihoods[sample, site, 0], likelihoods[sample, site, 1], likelihoods[sample, site, 2]
            if counts[sample, site, 0] + counts[sample, site, 1] == 0:
                if p0 != third or p1 != third or p2 != third:
                    bad[sample] += 1
            elif (
                not (np.isfinite(p0) and np.isfinite(p1) and np.isfinite(p2))
                or p0 < 0.0
                or p1 < 0.0
                or p2 < 0.0
                or abs(p0 + p1 + p2 - 1.0) > tolerance
            ):
                bad[sample] += 1
    return bad.sum()


@kernel(overloads="i32[3]:ro", cache=True, nogil=True, parallel=True)
def _observation_mask(counts):
    """One output allocation, without two full-contig comparison temporaries."""
    n, length = counts.shape[:2]
    observed = np.empty((n, length), np.bool_)
    for sample in prange(n):
        for site in range(length):
            observed[sample, site] = counts[sample, site, 0] > 0 or counts[sample, site, 1] > 0
    return observed


@kernel(overloads="i32[2]:ro, i32[2], u64[1]", cache=True, nogil=True)
def _scan_sample_pairs(row_counts, grid_seen, tail_buf):
    """Single-pass O(L) discovery of distinct (ref, alt) pairs in a 2D grid + bounded tail buffer."""
    gmax = grid_seen.shape[0] - 1
    cap = tail_buf.shape[0]
    n_grid = np.int64(0)
    n_tail = np.int64(0)
    deepest = np.int64(0)
    for site in range(row_counts.shape[0]):
        r = row_counts[site, 0]
        a = row_counts[site, 1]
        d = np.int64(r) + np.int64(a)
        if d > deepest:
            deepest = d
        if 0 <= r <= gmax and 0 <= a <= gmax:
            if grid_seen[r, a] < 0:
                grid_seen[r, a] = 1
                n_grid += 1
        else:
            if n_tail < cap:
                tail_buf[n_tail] = (np.uint64(np.uint32(r)) << np.uint64(32)) | np.uint64(np.uint32(a))
            n_tail += 1
    return n_grid, n_tail, deepest


@kernel(overloads="i32[2]:ro, i64, u64[1]", cache=True, nogil=True)
def _collect_tail_keys(row_counts, gmax, out):
    """Collect packed uint64 keys for sites outside [0, gmax]^2 when tail count exceeded initial buffer."""
    pos = np.int64(0)
    for site in range(row_counts.shape[0]):
        r = row_counts[site, 0]
        a = row_counts[site, 1]
        if not (0 <= r <= gmax and 0 <= a <= gmax):
            out[pos] = (np.uint64(np.uint32(r)) << np.uint64(32)) | np.uint64(np.uint32(a))
            pos += 1


@kernel(overloads="i32[2], u64[1]:ro, i32[2], i32[1]", cache=True, nogil=True)
def _merge_grid_and_tail(grid_map, tail_keys, pairs_out, tail_codes_out):
    """Assign consecutive codes in ascending uint64 key order across grid and sorted unique tail keys."""
    gsize = grid_map.shape[0]
    n_tail = tail_keys.shape[0]
    ti = np.int64(0)
    code = np.int32(0)
    mask32 = np.uint64(0xFFFFFFFF)
    shift32 = np.uint64(32)
    for r in range(gsize):
        r_hi = np.uint64(np.uint32(r)) << shift32
        for a in range(gsize):
            if grid_map[r, a] >= 0:
                gkey = r_hi | np.uint64(np.uint32(a))
                while ti < n_tail and tail_keys[ti] < gkey:
                    tk = tail_keys[ti]
                    pairs_out[code, 0] = np.int32(np.uint32(tk >> shift32))
                    pairs_out[code, 1] = np.int32(np.uint32(tk & mask32))
                    tail_codes_out[ti] = code
                    code += 1
                    ti += 1
                pairs_out[code, 0] = np.int32(r)
                pairs_out[code, 1] = np.int32(a)
                grid_map[r, a] = code
                code += 1
    while ti < n_tail:
        tk = tail_keys[ti]
        pairs_out[code, 0] = np.int32(np.uint32(tk >> shift32))
        pairs_out[code, 1] = np.int32(np.uint32(tk & mask32))
        tail_codes_out[ti] = code
        code += 1
        ti += 1


@kernel(overloads="i32[2]:ro, i32[2], u64[1]:ro, i32[1], u8[1]|u16[1]|u32[1]", cache=True, nogil=True)
def _encode_sample_codes(row_counts, grid_map, tail_keys, tail_codes, out):
    """Write per-site codes via O(1) L1-cached 2D grid lookup, binary-searching only rare tail counts."""
    gmax = grid_map.shape[0] - 1
    n_tail = tail_keys.shape[0]
    shift32 = np.uint64(32)
    for site in range(row_counts.shape[0]):
        r = row_counts[site, 0]
        a = row_counts[site, 1]
        if 0 <= r <= gmax and 0 <= a <= gmax:
            out[site] = grid_map[r, a]
        else:
            key = (np.uint64(np.uint32(r)) << shift32) | np.uint64(np.uint32(a))
            lo = np.int64(0)
            hi = n_tail
            while lo < hi:
                mid = (lo + hi) >> 1
                if tail_keys[mid] < key:
                    lo = mid + 1
                else:
                    hi = mid
            out[site] = tail_codes[lo]


@kernel(overloads="i32[2], f64*3, i64, f64[2], f64", cache=True, nogil=True)
def _sample_pair_likelihoods_checked(pairs, error_s, het_s, het_inverse, deepest, out_values, tolerance):
    """Evaluate and validate normalised GL triples on one sample's unique (ref, alt) pairs."""
    n_pairs = pairs.shape[0]
    if n_pairs == 0:
        return np.int64(0)
    le = -np.inf if error_s == 0.0 else math.log(error_s)
    l1e = -np.inf if error_s == 1.0 else math.log(1.0 - error_s)
    lh = -np.inf if het_s == 0.0 else math.log(het_s)
    l1h = -np.inf if het_s == 1.0 else math.log(1.0 - het_s)
    use_bb = het_inverse > 0.0 and 0.0 < het_s < 1.0
    pref_limit = min(deepest, _HET_PREFIX_CAP) if use_bb else 0
    het_pref = _het_prefix_3(het_s, het_inverse if use_bb else 0.0, pref_limit)
    kappa = (1.0 / het_inverse) if use_bb else 0.0
    lg_a = math.lgamma(het_s * kappa) if (use_bb and het_inverse >= 1e-5) else 0.0
    lg_b = math.lgamma((1.0 - het_s) * kappa) if (use_bb and het_inverse >= 1e-5) else 0.0
    lg_k = math.lgamma(kappa) if (use_bb and het_inverse >= 1e-5) else 0.0
    third = 1.0 / 3.0
    bad = np.int64(0)
    for i in range(n_pairs):
        ref = int(pairs[i, 0])
        alt = int(pairs[i, 1])
        depth = ref + alt
        if depth == 0:
            p0 = third
            p1 = third
            p2 = third
        else:
            p0, p1, p2 = _cell_probs_fast(
                le, l1e, lh, l1h, het_s, het_inverse, kappa, lg_a, lg_b, lg_k, het_pref, pref_limit, alt, ref, depth
            )
            if (
                not (np.isfinite(p0) and np.isfinite(p1) and np.isfinite(p2))
                or p0 < 0.0
                or p1 < 0.0
                or p2 < 0.0
                or abs(p0 + p1 + p2 - 1.0) > tolerance
            ):
                bad += 1
        out_values[i, 0] = p0
        out_values[i, 1] = p1
        out_values[i, 2] = p2
    return bad


@kernel(overloads="i32[2]:ro, f64*3, i64, f64[2], f64", cache=True, nogil=True)
def _sample_dense_likelihoods_checked(row_counts, error_s, het_s, het_inverse, lookup_depth, out_row, tolerance):
    """Single-sample non-parallel dense GL evaluation + validation for dense rows inside a mixed container."""
    length = row_counts.shape[0]
    if length == 0:
        return np.int64(0)
    deepest = np.int64(0)
    for site in range(length):
        depth = np.int64(row_counts[site, 0]) + np.int64(row_counts[site, 1])
        if depth > deepest:
            deepest = depth
    cap = min(lookup_depth, deepest)
    le = -np.inf if error_s == 0.0 else math.log(error_s)
    l1e = -np.inf if error_s == 1.0 else math.log(1.0 - error_s)
    lh = -np.inf if het_s == 0.0 else math.log(het_s)
    l1h = -np.inf if het_s == 1.0 else math.log(1.0 - het_s)
    use_bb = het_inverse > 0.0 and 0.0 < het_s < 1.0
    pref_limit = min(deepest, max(cap, _HET_PREFIX_CAP)) if use_bb else 0
    het_pref = _het_prefix_3(het_s, het_inverse if use_bb else 0.0, pref_limit)
    kappa = (1.0 / het_inverse) if use_bb else 0.0
    lg_a = math.lgamma(het_s * kappa) if (use_bb and het_inverse >= 1e-5) else 0.0
    lg_b = math.lgamma((1.0 - het_s) * kappa) if (use_bb and het_inverse >= 1e-5) else 0.0
    lg_k = math.lgamma(kappa) if (use_bb and het_inverse >= 1e-5) else 0.0
    third = 1.0 / 3.0
    bad = np.int64(0)
    if cap > 0 and length >= ((cap + 1) * (cap + 2)) // 2:
        table = np.empty((cap + 1, cap + 1, 3), np.float64)
        table_bad = np.zeros((cap + 1, cap + 1), np.bool_)
        table[0, 0, :] = third
        for depth in range(1, cap + 1):
            for alt in range(depth + 1):
                p0, p1, p2 = _cell_probs_fast(
                    le, l1e, lh, l1h, het_s, het_inverse, kappa, lg_a, lg_b, lg_k,
                    het_pref, pref_limit, alt, depth - alt, depth,
                )
                table[depth, alt, 0] = p0
                table[depth, alt, 1] = p1
                table[depth, alt, 2] = p2
                if (
                    not (np.isfinite(p0) and np.isfinite(p1) and np.isfinite(p2))
                    or p0 < 0.0
                    or p1 < 0.0
                    or p2 < 0.0
                    or abs(p0 + p1 + p2 - 1.0) > tolerance
                ):
                    table_bad[depth, alt] = True
        for site in range(length):
            ref = int(row_counts[site, 0])
            alt = int(row_counts[site, 1])
            depth = ref + alt
            if depth <= cap:
                out_row[site, 0] = table[depth, alt, 0]
                out_row[site, 1] = table[depth, alt, 1]
                out_row[site, 2] = table[depth, alt, 2]
                if table_bad[depth, alt]:
                    bad += 1
            else:
                p0, p1, p2 = _cell_probs_fast(
                    le, l1e, lh, l1h, het_s, het_inverse, kappa, lg_a, lg_b, lg_k,
                    het_pref, pref_limit, alt, ref, depth,
                )
                out_row[site, 0] = p0
                out_row[site, 1] = p1
                out_row[site, 2] = p2
                if (
                    not (np.isfinite(p0) and np.isfinite(p1) and np.isfinite(p2))
                    or p0 < 0.0
                    or p1 < 0.0
                    or p2 < 0.0
                    or abs(p0 + p1 + p2 - 1.0) > tolerance
                ):
                    bad += 1
    else:
        for site in range(length):
            ref = int(row_counts[site, 0])
            alt = int(row_counts[site, 1])
            depth = ref + alt
            if depth == 0:
                out_row[site, 0] = third
                out_row[site, 1] = third
                out_row[site, 2] = third
            else:
                p0, p1, p2 = _cell_probs_fast(
                    le, l1e, lh, l1h, het_s, het_inverse, kappa, lg_a, lg_b, lg_k,
                    het_pref, pref_limit, alt, ref, depth,
                )
                out_row[site, 0] = p0
                out_row[site, 1] = p1
                out_row[site, 2] = p2
                if (
                    not (np.isfinite(p0) and np.isfinite(p1) and np.isfinite(p2))
                    or p0 < 0.0
                    or p1 < 0.0
                    or p2 < 0.0
                    or abs(p0 + p1 + p2 - 1.0) > tolerance
                ):
                    bad += 1
    return bad


__all__ = ["likelihoods_by_sample", "_ROW_SUM_TOLERANCE"]
