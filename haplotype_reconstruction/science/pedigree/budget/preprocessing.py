"""Panel column compression, static-donor occupancy, noise allowance, and GBDT leaf evaluation."""

import math

import numpy as np
from numba import prange

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .parameters import (
    KIND_SINGLE,
    KIND_UNRESOLVED,
    NAME_CONFLICT_WEIGHT,
    X_SINGLE_ERROR,
)

# Above this raw-label width, direct O(width^2) lookup tables switch to sort/radix fallbacks (A26-10).
_DENSE_WIDTH_LIMIT = 256


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _tree_prediction(v, trees, ti, stack, mass):
    """Evaluate the fitted partition of unity with a depth-first stack.

    Each internal node stores (feature, lower, left, right, upper).
    These are the same interval endpoints used in the split search and
    the simultaneous fit of all leaves. A leaf stores (-1, contribution).
    Missing observations take the right branch.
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
        lower = trees[ti, ni, 1]
        if f < 0:
            result += weight * lower
            continue
        value = v[f]
        upper = trees[ti, ni, 4]
        if value <= lower:
            stack[top] = int(trees[ti, ni, 2])
        elif value >= upper or math.isnan(value):
            stack[top] = int(trees[ti, ni, 3])
        else:
            x = (value - lower) / (upper - lower)
            right = x * x * (3.0 - 2.0 * x)
            stack[top] = int(trees[ti, ni, 3])
            mass[top] = weight * right
            top += 1
            stack[top] = int(trees[ti, ni, 2])
            mass[top] = weight * (1.0 - right)
        top += 1
    return result


@kernel(overloads="f64[1], f64, f64[3]", cache=True, nogil=True)
def _gbdt_eval(v, base, trees):
    """Evaluate the ensemble in tree order with one shared traversal stack."""
    stack = np.empty(trees.shape[1], np.int32)
    mass = np.empty(trees.shape[1], np.float64)
    value = base
    for ti in range(trees.shape[0]):
        value += _tree_prediction(v, trees, ti, stack, mass)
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


@kernel(overloads=OVERLOADS["preprocessing.occupancy"], cache=True, nogil=True, parallel=True)
def occupancy(raw, ends, evidence):
    """Component-wide trajectory flatness and distributional overlap.

    Compare paths on the same component rather than pairing local labels at
    different loci. Change cost is the minimum expected unordered conflict
    with a fixed genotype. Sharing is the overlap of two empirical diploid
    distributions under the same threshold, with self homozygosity on the
    diagonal. Genotype keys here only compress repeated array lookups.
    """
    n, b, _ = raw.shape
    if b == 0 or n == 0 or len(ends) == 0:
        return np.zeros(n), np.zeros(n)
    used = np.zeros(n)
    dev = np.zeros(n)
    together = np.zeros((n, n))
    available = np.zeros((n, n))
    offsets, widths, u, q = evidence
    first = 0
    for end in ends:
        span = end - first
        if span <= 0:
            continue
        width = widths[first]
        # Component-local trajectories share one axis. Average the pair
        # evidence over bins before comparing their empirical distributions.
        cost = np.empty((width, width))
        agree = np.empty((width, width))
        for x in prange(width):
            for y in range(width):
                clash = support = 0.0
                for k in range(first, end):
                    pos = offsets[k] + x * width + y
                    clash += u[pos]
                    support += q[pos] - u[pos]
                cost[x, y] = clash / span
                agree[x, y] = support / span
        count = np.zeros(n, np.int64)
        homo = np.zeros(n)
        space = min(span, width * width)
        left = np.empty((n, space), np.int16)
        right = np.empty_like(left)
        mass = np.empty((n, space))
        for i in prange(n):
            index = np.full((width, width), -1, np.int32)
            m = 0
            total = 0.0
            for k in range(first, end):
                a = raw[i, k, 0]
                b0 = raw[i, k, 1]
                if min(a, b0) < 0:
                    continue
                x, y = min(a, b0), max(a, b0)
                w = min(q[offsets[k] + x * (width + 1)], q[offsets[k] + y * (width + 1)])
                if w <= 0:
                    continue
                slot = index[x, y]
                if slot < 0:
                    slot = m
                    index[x, y] = m
                    left[i, m], right[i, m] = x, y
                    mass[i, m] = 0.0
                    m += 1
                mass[i, slot] += w
                total += w
            if not m:
                continue
            count[i] = m
            used[i] += total
            best = 1.0
            self_overlap = 0.0
            for j in range(m):
                mass[i, j] /= total
                self_overlap += mass[i, j] * agree[left[i, j], right[i, j]]
            # Each support size is <= span and <= K². A product of two
            # supports costs at most span * K², even on fragmented panels.
            for j in range(m):
                x, y = left[i, j], right[i, j]
                diff = 0.0
                for r in range(m):
                    a, d = left[i, r], right[i, r]
                    diff += mass[i, r] * min(max(cost[x, a], cost[y, d]), max(cost[x, d], cost[y, a]))
                best = min(best, diff)
            homo[i] = self_overlap
            dev[i] += total * best
        for i in prange(n):
            if not count[i]:
                continue
            available[i, i] += span
            together[i, i] += span * homo[i]
            for j in range(i):
                if not count[j]:
                    continue
                overlap = 0.0
                for p in range(count[i]):
                    x, y = left[i, p], right[i, p]
                    matched = 0.0
                    for r in range(count[j]):
                        a, d = left[j, r], right[j, r]
                        shared = max(agree[x, a], agree[x, d], agree[y, a], agree[y, d])
                        matched += mass[j, r] * shared
                    overlap += mass[i, p] * matched
                available[i, j] += span
                together[i, j] += span * min(1.0, overlap)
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


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def singleton_risk(calibrated, conflict):
    """Panel error enters the fitted score. Only direct donor conflict further inflates its calibrated risk."""
    return min(1.0, calibrated * math.exp(min(40.0, NAME_CONFLICT_WEIGHT * conflict)))


@kernel(overloads=OVERLOADS["preprocessing.account_for_noise"], cache=True, nogil=True)
def account_for_noise(x, kind, edges, risks, budget):
    """Withdraw weak singletons. The graph then rechecks dependent claims using the updated edge weights."""
    for i in range(len(kind)):
        if kind[i] == KIND_SINGLE:
            risk = singleton_risk(risks[i, KIND_SINGLE], x[i, X_SINGLE_ERROR])
            risks[i, KIND_SINGLE] = risk
            if risk > budget:
                edges[i, 0] = -1
                kind[i] = KIND_UNRESOLVED
