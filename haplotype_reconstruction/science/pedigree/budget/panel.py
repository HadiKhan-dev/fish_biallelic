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
from .cluster import signatures
from .decide import decide
from .directional import error_rates
from .lineage import exposure_from_tables, paths
from .occupancy import occupancy
from .parameters import (
    D_DONOR_CHANGES,
    D_DONOR_HOMO,
    D_EXPOSED,
    D_FORCED_EXCHANGES,
    D_IDENTICAL,
    D_INCOMPATIBLE,
    D_KNOWN,
    D_LONGEST_TRACT,
    ER_COVERAGE,
    KIND_UNRESOLVED,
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
                    dyad[c, p, D_KNOWN] += 1
                    dyad[c, p, D_IDENTICAL] += int((x == a and y == d) or (y == a and x == d))
                    dyad[c, p, D_DONOR_HOMO] += int(a == d)
                    dyad[c, p, D_EXPOSED] += int(l != r)
                    if l or r:
                        run = 0
                    else:
                        run += 1
                        dyad[c, p, D_INCOMPATIBLE] += 1
                        dyad[c, p, D_LONGEST_TRACT] = max(run, dyad[c, p, D_LONGEST_TRACT])
                    u, v = raw[p, k]
                    sa, sb = min(u, v), max(u, v)
                    if sa != pa or sb != pb:
                        if pa >= 0:
                            dyad[c, p, D_DONOR_CHANGES] += 1
                        old = -1
                        pa, pb = sa, sb
                    if a != d and l != r:
                        h = x if l else y
                        hit = u if h == a else v
                        if old >= 0 and hit != old:
                            dyad[c, p, D_FORCED_EXCHANGES] += 1
                        old = hit
                lo = hi
        # The identity of the best two rows and the best row containing
        # each possible donor suffice for all reverse and competitor terms.
        # Accepted best must be unique. No donor may be its own target.
        seen = np.zeros(n, np.bool_)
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
                if known == 0:
                    continue
                seen[p] = True
                seen[q] = True
                mis = max(0, known - correct - dyad[c, p, D_LONGEST_TRACT] - dyad[c, q, D_LONGEST_TRACT])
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


@kernel(overloads=OVERLOADS["panel.observed"], cache=True, nogil=True)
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


def predict(local, raw, sizes, n_contigs, *, curves, model):
    """A nonempty second_set on a partial confirms two parents. Its risk covers the whole assertion."""
    local = np.asarray(local)
    raw = np.asarray(raw)
    if local.ndim != 3 or raw.ndim != 3 or local.shape != raw.shape or local.shape[-1] != 2:
        raise ValueError("local labels and raw trajectories must be matching [N, B, 2] arrays")
    if local.dtype.kind not in "iu" or raw.dtype.kind not in "iu":
        raise ValueError("local labels and raw trajectories must be integer arrays")
    n, b, _ = local.shape
    n_contigs = int(n_contigs)
    if n_contigs < 0:
        raise ValueError("n_contigs must be non-negative")
    sizes_arr = np.asarray(sizes, dtype=np.int64)
    if sizes_arr.ndim != 1 or int(sizes_arr.sum()) != b or (len(sizes_arr) and int(sizes_arr.min()) < 0):
        raise ValueError("local labels, raw trajectories and component partition must agree")
    if not np.array_equal(local < 0, raw < 0):
        raise ValueError("local labels and raw trajectories must have matching missingness")
    if b == 0 or n < 4 or n_contigs == 0:
        return Claims(
            np.full(n, KIND_UNRESOLVED, np.int32),
            np.full((n, 2), -1, np.int32),
            np.zeros((n, 4)),
            np.ones((n, 4)),
            np.zeros((n, 8)),
            np.zeros((n, n), np.bool_),
            np.ones(n),
            bins=b,
        )
    if local.dtype != np.int16 and (int(local.min()) < -32768 or int(local.max()) > 32767):
        raise ValueError("local labels exceed int16 range")
    if raw.dtype != np.int16 and (int(raw.min()) < -32768 or int(raw.max()) > 32767):
        raise ValueError("raw trajectories exceed int16 range")
    local = np.require(local, dtype=np.int16, requirements=("C", "W", "A"))
    raw = np.require(raw, dtype=np.int16, requirements=("C", "W", "A"))
    sizes_arr = np.ascontiguousarray(sizes_arr[sizes_arr > 0], dtype=np.int64)
    local, raw, sizes = reduced(local, raw, sizes_arr)
    b = local.shape[1]
    ends = np.cumsum(sizes, dtype=np.int64)
    flat, reuse = occupancy(raw, ends)
    stats = scan(local, raw, ends)
    er = error_rates(raw, ends)
    x = observed(*stats[:7], b, n_contigs, np.ascontiguousarray(er[:, ER_COVERAGE]))
    row = np.arange(n)
    donor = x[:, X_SINGLE_DONOR].astype(int)
    co = np.column_stack([a[row, donor] for a in stats[7:]]) / b
    co[donor < 0] = 0.0
    sig = signatures(raw, ends)
    lp = paths(x, stats[0], stats[1], n_contigs, b)
    exp = exposure_from_tables(x, stats[0], stats[1], b, lp, er, sig)
    result = decide(
        x, stats[0], stats[1], n_contigs, b, flat, reuse, co, raw, ends, curves, model, (lp, er, sig, exp)
    )
    second, risk = release_sets(
        x, stats[0], stats[1], n_contigs, b, raw, ends, result[0], result[1], curves[7], exp
    )
    return Claims(*result, second, risk, bins=b)
