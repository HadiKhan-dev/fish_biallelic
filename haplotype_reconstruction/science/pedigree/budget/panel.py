"""Exact best two donors from released local classes. Does not allocate an N³ count cube.

The decision stage uses an empirical error
model for exact pairs, counts and single identities. Withholding is not negative evidence
for parent count. The caller supplies unphased, bin-local classes and the
corresponding component trajectories in the same track order. Unknown = -1.
"""

import math
from dataclasses import dataclass

import numpy as np
from numba import prange

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .decide import decide
from .occupancy import occupancy
from .resolution import reduced
from .second import release as release_sets


@kernel(overloads=OVERLOADS["panel.popcount"], cache=True, nogil=True)
def popcount(v):
    v -= (v >> np.uint64(1)) & np.uint64(0x5555555555555555)
    v = (v & np.uint64(0x3333333333333333)) + ((v >> np.uint64(2)) & np.uint64(0x3333333333333333))
    v = (v + (v >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (v * np.uint64(0x0101010101010101)) >> np.uint64(56)


@kernel(overloads=OVERLOADS["panel.scan"], cache=True, nogil=True, parallel=True)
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
    for c in prange(n):
        masks = np.zeros((n, 3, (bins + 63) // 64), np.uint64)
        for p in range(n):
            if c == p:
                continue
            lo = 0
            for hi in ends:
                old = -1
                pa, pb = -1, -1
                run = 0
                for k in range(lo, hi):
                    x, y = local[c, k]
                    a, d = local[p, k]
                    if min(x, y, a, d) < 0:
                        continue
                    l = x == a or x == d
                    r = y == a or y == d
                    w = k // 64
                    bit = np.uint64(1) << np.uint64(k % 64)
                    masks[p, 0, w] |= bit
                    if l:
                        masks[p, 1, w] |= bit
                    if r:
                        masks[p, 2, w] |= bit
                    dyad[c, p, 0] += 1
                    dyad[c, p, 2] += int((x == a and y == d) or (y == a and x == d))
                    dyad[c, p, 3] += int(a == d)
                    dyad[c, p, 4] += int(l != r)
                    if l or r:
                        run = 0
                    else:
                        run += 1
                        dyad[c, p, 1] += 1
                        dyad[c, p, 7] = max(run, dyad[c, p, 7])
                    u, v = raw[p, k]
                    sa, sb = min(u, v), max(u, v)
                    if sa != pa or sb != pb:
                        if pa >= 0:
                            dyad[c, p, 5] += 1
                        old = -1
                        pa, pb = sa, sb
                    if a != d and l != r:
                        h = x if l else y
                        hit = u if h == a else v
                        if old >= 0 and hit != old:
                            dyad[c, p, 6] += 1
                        old = hit
                lo = hi
        # The identity of the best two rows and the best row containing
        # each possible donor suffice for all reverse and competitor terms.
        # Accepted best must be unique. No donor may be its own target.
        for p in range(n):
            if p == c:
                continue
            for q in range(p):
                if q == c:
                    continue
                known = 0
                correct = 0
                for w in range(masks.shape[2]):
                    known += np.int64(popcount(masks[p, 0, w] & masks[q, 0, w]))
                    correct += np.int64(popcount((masks[p, 1, w] & masks[q, 2, w]) | (masks[p, 2, w] & masks[q, 1, w])))
                mis = max(0, known - correct - dyad[c, p, 7] - dyad[c, q, 7])
                residual[c, p] = min(residual[c, p], mis)
                residual[c, q] = min(residual[c, q], mis)
                callable_bins[c, p] = min(callable_bins[c, p], known)
                callable_bins[c, q] = min(callable_bins[c, q], known)
                if known == 0:
                    continue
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
        if second[c] >= 2 or best[c] == second[c]:
            pair[c, 0] = pair[c, 1] = -1
    return pair, dyad, best, second, containing, mismatch, overlap, residual, callable_bins


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def proposal_weight(pair, w, i, j):
    return w[i] if (pair[i, 0] == j or pair[i, 1] == j) else 0.0


@kernel(overloads=OVERLOADS["panel.observed"], cache=True, nogil=True)
def observed(pair, d, best, second, containing, err, coverage, b, h):
    """Reconstruct only the dense-reference features needed by the fitted law."""
    n = len(pair)
    mass = np.zeros(n)
    vote = np.zeros(n)
    nov = np.zeros(n)
    sums = np.zeros((n, 8))
    x = np.zeros((n, 118))
    x[:, 78] = -1.0
    # Per-child summary includes evidence from each competing reverse assignment.
    for c in range(n):
        nov[c] = np.max(d[:, c, 5])
        p, q = pair[c]
        if p < 0:
            continue
        gap = second[c] - best[c]
        mass[c] = math.exp(-40 * err[c]) * (-math.expm1(-30 * gap))
        vote[c] = math.exp(-25 * err[c]) * (-math.expm1(-40 * gap))
        x[c, 0] = err[c]
        x[c, 1] = gap
        x[c, 2] = min(containing[p, c], containing[q, c])
        x[c, 12] = max(d[c, p, 7] / d[c, p, 0], d[c, q, 7] / d[c, q, 0])
        x[c, 14] = coverage[c]
        x[c, 42] = (d[p, c, 5] + d[q, c, 5] - d[c, p, 5] - d[c, q, 5]) * 0.25
        x[c, 45] = (d[c, p, 6] + d[c, q, 6] - d[p, c, 6] - d[q, c, 6]) * 0.5
        x[c, 68] = d[p, q, 1] / max(1, d[p, q, 0])
        hetero = 1.0 - max(d[c, p, 3] / d[c, p, 0], d[c, q, 3] / d[c, q, 0])
        sums[c, 0] = mass[c]
        sums[c, 1] = mass[c] * x[c, 42]
        sums[c, 2] = mass[c] * x[c, 45]
        sums[c, 3] = mass[c] * hetero
        sums[c, 4] = mass[c] * err[c]
    kids = np.zeros(n)
    sg = np.zeros((n, n))
    for c in range(n):
        for j in range(n):
            v = d[c, j, 0]
            if not v:
                continue
            use = v / b
            left = proposal_weight(pair, mass, c, j)
            right = proposal_weight(pair, mass, j, c)
            share = math.exp(-40 * d[c, j, 1] / v) * use
            sums[c, 5] += share
            sums[c, 6] += share * (1.0 - left) * (1.0 - right)
            kids[j] += proposal_weight(pair, vote, c, j)
            u = (d[j, c, 5] - d[c, j, 5]) / 2.0
            w = d[c, j, 6] - d[j, c, 6]
            orientation = 1.0 / (1.0 + math.exp(min(700.0, -0.5 * u - 0.5 * w)))
            rate = (d[c, j, 1] + 0.5) / (v + 1.0)
            sg[c, j] = (
                math.exp(-32 * rate - 32 * d[c, j, 7] / v)
                * orientation
                * use
                * (1.0 - proposal_weight(pair, vote, j, c))
            )
    totals = sums.sum(axis=0)
    for c in range(n):
        p, q = pair[c]
        if p < 0:
            continue
        t = totals - sums[c]
        m = t[0] + 1.0e-6
        x[c, 25] = max(0.0, t[0] / (n - 1))
        x[c, 28] = t[3] / m
        x[c, 30] = t[6] / (t[5] + 1.0)
        x[c, 32] = t[4] / m
        x[c, 50] = coverage[c] * (0.5 * (max(0.0, t[1] / m) + max(0.0, t[2] / m)) + h * math.log(2.0))
        x[c, 69] = max(proposal_weight(pair, vote, p, q), proposal_weight(pair, vote, q, p))
        x[c, 70] = min(kids[p], kids[q]) - vote[c]
        x[c, 74] = min(nov[p], nov[q])
        x[c, 75] = np.mean(nov)
        for i in range(n):
            if i != c and pair[i, 0] == p and pair[i, 1] == q:
                x[c, 36] += mass[i] * mass[i]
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
        if j < 0:
            continue
        x[c, 78] = j
        v = d[c, j, 0]
        x[c, 80] = d[c, j, 1] / v
        x[c, 81] = d[c, j, 7] / v
        x[c, 82] = v / b
        x[c, 83] = d[c, j, 2] / v
        x[c, 84] = d[c, j, 4] / v
        x[c, 85] = d[c, j, 6]
        x[c, 86] = d[j, c, 6]
        x[c, 87] = (d[j, c, 5] - d[c, j, 5]) / 2.0
        x[c, 88] = d[c, j, 5]
        x[c, 89] = (1.0 + d[j, c, 5]) / (1.0 + d[c, j, 5])
        x[c, 92] = kids[j] - proposal_weight(pair, vote, c, j)
        x[c, 93] = sg[c, j]
        x[c, 96] = runner
        x[c, 97] = sg[j, c]
        x[c, 98] = d[c, j, 6] - d[j, c, 6]
    return x


@dataclass(frozen=True)
class Claims:
    kind: np.ndarray
    edges: np.ndarray
    scores: np.ndarray
    risks: np.ndarray
    indicators: np.ndarray
    second_set: np.ndarray
    set_risk: np.ndarray


TYPES = ("pair", "none_observed", "single", "partial", "unresolved")
# Base claims only. A released second_set updates the partial count to (2, 2).
BOUNDS = ((2, 2), (0, 0), (1, 1), (1, 2), (0, 2))


def predict(local, raw, sizes, n_contigs, *, curves, model):
    """A nonempty second_set on a partial confirms two parents. Its risk covers the whole assertion."""
    n, b, _ = local.shape
    if local.shape != raw.shape or local.shape[-1] != 2 or sum(sizes) != b or min(sizes, default=0) < 0:
        raise ValueError("local labels, raw trajectories and component partition must agree")
    if b == 0 or n < 4 or n_contigs == 0:
        return Claims(
            np.full(n, -1, np.int32),
            np.full((n, 2), -1, np.int32),
            np.zeros((n, 4)),
            np.ones((n, 4)),
            np.zeros((n, 8)),
            np.zeros((n, n), np.bool_),
            np.ones(n),
        )
    local, raw, sizes = reduced(local, raw, sizes)
    b = local.shape[1]
    ends = np.cumsum(sizes, dtype=np.int64)
    flat, reuse = occupancy(raw, ends)
    stats = scan(local, raw, ends)
    x = observed(*stats[:7], b, int(n_contigs))
    row = np.arange(n)
    donor = x[:, 78].astype(int)
    co = np.column_stack([a[row, donor] for a in stats[7:]]) / b
    co[donor < 0] = 0.0
    result = decide(x, stats[0], stats[1], int(n_contigs), b, flat, reuse, co, raw, ends, curves, model)
    second, risk = release_sets(x, stats[0], stats[1], int(n_contigs), b, raw, ends, result[0], result[1], curves[7])
    return Claims(*result, second, risk)
