"""Best two donors (exact for N - 1 <= TRIO_SCAN_CANDIDATE_CAP; top-M pruned above), dyad scan, transmission dynamics, and coherent-graph pair score.

The decision stage uses an empirical error model for exact pairs, counts and single
identities. Withholding is not negative evidence for parent count. The caller supplies
unphased raw trajectories and per-bin SNP conflict and support weights. Unknown = -1.
"""

import math
from dataclasses import dataclass

import numpy as np
from numba import prange

from ....core.kernels import kernel
from ..kernels.budget import OVERLOADS
from .parameters import (
    D_DONOR_CHANGES,
    D_DONOR_HET,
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
    X_COPARENT_LINK,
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
from .similarity import conflict, match
from .transmission import genotype_change_at
from .transmission import metrics as metrics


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
    undirected_pairs: tuple[tuple[int, int], ...] = ()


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
def _set_bit_range(arr, row, s, e):
    """Set bits [s, e) in a uint64 bitset word array (s < e)."""
    ws = s >> 6
    we = (e - 1) >> 6
    bs = np.uint64(s & 63)
    be = np.uint64((e - 1) & 63)
    all1 = np.uint64(0xFFFFFFFFFFFFFFFF)
    lo_mask = all1 << bs
    hi_mask = all1 >> (np.uint64(63) - be)
    if ws == we:
        arr[row, ws] |= lo_mask & hi_mask
    else:
        arr[row, ws] |= lo_mask
        for w in range(ws + 1, we):
            arr[row, w] = all1
        arr[row, we] |= hi_mask


_ANCHOR_TILE = 64


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def proposal_weight(pair, w, i, j):
    return w[i] if (pair[i, 0] == j or pair[i, 1] == j) else 0.0


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _linked_support(pair, vote, c, i, j):
    """Excess support for one proposed parent being the other's parent.

    A nomination involving the child cannot explain the generation gap.
    A reverse nomination offsets support only by its own vote, which
    vanishes when the best and second-best pairs tie.
    """
    first = proposal_weight(pair, vote, i, j)
    second = proposal_weight(pair, vote, j, i)
    if first > second:
        return 0.0 if pair[i, 0] == c or pair[i, 1] == c else first - second
    return 0.0 if pair[j, 0] == c or pair[j, 1] == c else second - first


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
    h2_v = np.empty(k2, np.float64)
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


# The direct SNP channel on up to fourteen selected sites is exactly representable
# with this power-of-two denominator in signed int16. Wider inputs use doubles.
_UNIT = 1 << 14


@kernel(overloads="i16[3], i64[1], (i64[1]*2, f64[1]*2), uni(f64, 4)", cache=True, nogil=True)
def _repeated_evidence(raw, ends, evidence, channel):
    """Compress only constant evidence matrices within a component, never raw labels alone."""
    n, bins, _ = raw.shape
    if channel[2] < 0.0:
        return np.empty((0, 0), np.int32)
    offsets, widths, u, q = evidence
    same = np.zeros(bins, np.bool_)
    for k in range(1, bins):
        if widths[k] != widths[k - 1]:
            continue
        same[k] = True
        for j in range(offsets[k + 1] - offsets[k]):
            if u[offsets[k] + j] != u[offsets[k - 1] + j]:
                same[k] = False
                break
    for k in ends:
        if k < bins:
            same[k] = False
    if not np.any(same):
        return np.empty((0, 0), np.int32)
    end = np.empty((n, bins), np.int32)
    for i in range(n):
        hi = bins
        for k in range(bins - 1, -1, -1):
            end[i, k] = hi
            if not same[k] or raw[i, k, 0] != raw[i, k - 1, 0] or raw[i, k, 1] != raw[i, k - 1, 1]:
                hi = k
    return end


@kernel(overloads="f64[1], i64[1]*2, i64, f64*2, i64*2, i64[1]*2, f64[1]", cache=True, nogil=True)
def _overwrite_hit(stops, labels, times, count, lo, hi, hit, k, offsets, widths, u):
    """Replace [lo, hi) in the partition of resolution space, returning its exchange mass.

    Each segment carries the last forced donor copy and its bin, or -1 after a
    distinguishable change in the donor. Preserve both uncovered flanks, even
    when the new hit and the preceding hit have the same label: their bins may
    distinguish the next copy differently. All ends are U or 1-M. The direct
    channel has finitely many such values (binary64 rounds 1-2^-54 to one),
    independent of chromosome length and sample or founder count.
    """
    first = 0
    while stops[first] <= lo:
        first += 1
    insert = first + int(lo > (stops[first - 1] if first else 0.0))
    last = first
    left = lo
    exchanged = 0.0
    while True:
        old_hit = labels[last]
        if hit >= 0 and old_hit >= 0 and old_hit != hit:
            key = old_hit * widths[k] + hit
            distinguish = min(u[offsets[times[last]] + key], u[offsets[k] + key])
            exchanged += max(0.0, min(hi, stops[last], distinguish) - left)
        if stops[last] >= hi:
            break
        left = stops[last]
        last += 1
    # The old last segment also supplies the right flank when the cut is interior.
    tail = last + int(stops[last] == hi)
    shift = insert + 1 - tail
    if shift > 0:
        for j in range(count - 1, tail - 1, -1):
            stops[j + shift], labels[j + shift], times[j + shift] = stops[j], labels[j], times[j]
    elif shift < 0:
        for j in range(tail, count):
            stops[j + shift], labels[j + shift], times[j + shift] = stops[j], labels[j], times[j]
    if insert > first:
        stops[first] = lo
    stops[insert], labels[insert], times[insert] = hi, hit, k
    return count + shift, exchanged


@kernel(overloads="i64, i16[3], i64[1], (i64[1]*2, f64[1]*2), f64[3], i32[2]*3", cache=True, nogil=True)
def _scan_phase1_row(c, raw, ends, evidence, dyad, diploid, hemi, jump):
    """Single-donor evidence on complete bins. Keep separate raw counts for safe trio bounds."""
    # One reset boundary and two hit boundaries per bin at most. Reuse the
    # same storage for every donor and component of this focal sample.
    capacity = 3 * raw.shape[1] + 1
    stops = np.empty(capacity)
    labels = np.empty(capacity, np.int64)
    times = np.empty(capacity, np.int64)
    offsets, widths, u, q = evidence
    for p in range(len(raw)):
        if c == p:
            continue
        known = errors = identical = homo = het = exposed = changes = exchanges = longest = 0.0
        dip = single = start = 0
        for end in ends:
            run = 0.0
            previous = -1
            segments = np.int64(1)
            stops[0], labels[0], times[0] = 1.0, -1, -1
            pa = pb = -1
            t = start
            while t < end:
                k = np.int64(t)
                t = min(jump[c, k], jump[p, k]) if len(jump) else k + 1
                width = t - k
                a, b = raw[p, k, 0], raw[p, k, 1]
                if min(a, b) < 0:
                    continue
                x, y = raw[c, k, 0], raw[c, k, 1]
                if min(x, y) < 0:
                    single += width * int(max(x, y) >= 0)
                    continue
                dip += width
                xx = offsets[k] + widths[k] * x
                yy = offsets[k] + widths[k] * y
                xa, xb = u[xx + a], u[xx + b]
                ya, yb = u[yy + a], u[yy + b]
                mx, nx = q[xx + a] - xa, q[xx + b] - xb
                my, ny = q[yy + a] - ya, q[yy + b] - yb
                left, right = min(xa, xb), min(ya, yb)
                ml, mr = max(mx, nx), max(my, ny)
                fail, fit = min(left, right), max(ml, mr)
                if fail + fit == 0.0:
                    continue
                known += width * (fail + fit)
                errors += width * fail
                identical += width * max(min(mx, ny), min(my, nx))
                donor_key = offsets[k] + widths[k] * a + b
                hetero = u[donor_key]
                # Intersect donor evidence with the two supported intervals for this dyad.
                same = q[donor_key] - hetero
                homo += width * (min(fit, same) + max(0.0, same + fail - 1.0))
                het += width * (min(fail, hetero) + max(0.0, hetero + fit - 1.0))
                # Unique transmission requires one supported and one rejected child copy.
                exposed += width * max(0.0, ml + right - 1.0, mr + left - 1.0)
                # Mirror-symmetric gapped tract. Unsupported bins contribute zero.
                run = max(0.0, run + width * (fail - 4.0 * fit))
                longest = max(longest, run)

                # A persistent raw pair implies exactly zero change, even across a track swap.
                # Otherwise both possible unphased assignments must require a visible change.
                sa, sb = min(a, b), max(a, b)
                if previous >= 0 and (sa != pa or sb != pb):
                    change = genotype_change_at(offsets, widths, u, previous, k, pa, pb, sa, sb)
                    changes += change
                    # Between successive forced hits only resolutions at which
                    # the donor could have remained unchanged count as exchange.
                    if change > 0.0 and (labels[0] >= 0 or stops[0] < change):
                        segments, _ = _overwrite_hit(
                            stops, labels, times, segments, 0.0, change, np.int64(-1), k, offsets, widths, u,
                        )
                previous, pa, pb = k, sa, sb

                # At a common resolution z a particular donation is forced on
                # [1-match, min(three contrary conflicts, donor heterozygosity)).
                # At most one such interval can be nonempty because U + M <= 1.
                # Intersect both hits and the intervening continuity interval
                # before counting a switch, symmetrically in chromosome order.
                weight = 0.0
                lo = hi = 0.0
                hit = np.int64(-1)
                for support, reject, label in (
                    (mx, min(xb, right, hetero), a),
                    (my, min(yb, left, hetero), a),
                    (nx, min(xa, right, hetero), b),
                    (ny, min(ya, left, hetero), b),
                ):
                    if support + reject - 1.0 > weight:
                        weight = support + reject - 1.0
                        lo, hi, hit = 1.0 - support, reject, label
                if weight > 0.0:
                    segments, exchanged = _overwrite_hit(
                        stops, labels, times, segments, lo, hi, hit, k, offsets, widths, u,
                    )
                    exchanges += exchanged
            start = end
        diploid[c, p] = dip
        hemi[c, p] = single
        dyad[c, p, D_KNOWN] = known
        dyad[c, p, D_INCOMPATIBLE] = errors
        dyad[c, p, D_IDENTICAL] = identical
        dyad[c, p, D_DONOR_HOMO] = homo
        dyad[c, p, D_DONOR_HET] = het
        dyad[c, p, D_EXPOSED] = exposed
        dyad[c, p, D_DONOR_CHANGES] = changes
        dyad[c, p, D_FORCED_EXCHANGES] = exchanges
        dyad[c, p, D_LONGEST_TRACT] = min(longest, errors)


@kernel(overloads="(i64[1]*2, f64[1]*2)", cache=True, nogil=True)
def _channel(evidence):
    """Bounds for word-parallel rejection. The two cutoffs affect only work, never the model.

    If there are at most two positive conflict values and a common Q, the bit counts
    are already exact for the full channel. Otherwise every competitive pair receives
    the full continuous score. Three differences have detection probability 7/8.
    """
    u, q = evidence[2], evidence[3]
    exact_units = 1.0
    low, high, top, support = 1.0, 1.0, 0.0, 0.0
    if len(q):
        support = q[0]
    for i in range(len(u)):
        v = u[i]
        if v * _UNIT != int(v * _UNIT) or q[i] * _UNIT != int(q[i] * _UNIT):
            exact_units = 0.0
        if v > 0.0:
            low = min(low, v)
            top = max(top, v)
            if v >= 0.875:
                high = min(high, v)
        if q[i] != support:
            support = -1.0
    if support >= 0.0:
        high = max(low, top)
        for i in range(len(u)):
            if low < u[i] < high:
                support = -1.0
                high = 0.875
                break
    return low, max(high, low), support, exact_units


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _scratch(rows, bins, channel, bounded):
    words = (bins + 63) >> 6 if bounded or channel[2] >= 0.0 else 0
    masks = np.zeros((rows, 5, words), np.uint64)
    length = bins if channel[2] < 0.0 else 0
    fixed = np.empty((rows, 4, length if channel[3] else 0), np.int16)
    full = np.empty((rows, 4, 0 if channel[3] else length), np.float64)
    return masks, fixed, full


@kernel(
    overloads="i64*2, i16[3], (i64[1]*2, f64[1]*2), uni(f64, 4), i32[2], u64[2], i16[2], f64[2]",
    cache=True,
    nogil=True,
)
def _profile(c, p, raw, evidence, channel, jump, masks, fixed, full):
    """A child copy can be explained by either donor copy. Missing diploid donors are unusable.

    A hemizygous child requires only one explanation. Set the second child slot to
    unconditional success to implement that OR via the same two-assignment algebra.
    """
    offsets, widths, u, q = evidence
    t = 0
    while t < raw.shape[1]:
        k = t
        t = min(jump[c, k], jump[p, k]) if len(jump) else k + 1
        x, y = raw[c, k, 0], raw[c, k, 1]
        a, b = raw[p, k, 0], raw[p, k, 1]
        if min(a, b) < 0 or max(x, y) < 0:
            if channel[2] < 0.0:
                if channel[3]:
                    fixed[0, k] = fixed[1, k] = -1
                    fixed[2, k] = fixed[3, k] = 0
                else:
                    full[0, k] = full[1, k] = -1.0
                    full[2, k] = full[3, k] = 0.0
            continue
        if x < 0:
            x, y = y, x
        xx = offsets[k] + widths[k] * x
        yy = offsets[k] + widths[k] * max(0, y)
        xa, xb = u[xx + a], u[xx + b]
        ya, yb = u[yy + a], u[yy + b]
        left = min(xa, xb)
        right = min(ya, yb) if y >= 0 else 0.0
        if channel[2] < 0.0:
            ml = max(q[xx + a] - xa, q[xx + b] - xb)
            mr = 1.0 if y < 0 else max(q[yy + a] - ya, q[yy + b] - yb)
            if channel[3]:
                fixed[0, k], fixed[1, k] = left * _UNIT, right * _UNIT
                fixed[2, k], fixed[3, k] = ml * _UNIT, mr * _UNIT
            else:
                full[0, k], full[1, k] = left, right
                full[2, k], full[3, k] = ml, mr
        if masks.shape[1] == 0:
            continue
        if t == k + 1:
            w = k >> 6
            bit = np.uint64(1) << np.uint64(k & 63)
            masks[0, w] |= bit
            masks[1, w] |= bit if left == 0.0 else np.uint64(0)
            masks[2, w] |= bit if right == 0.0 else np.uint64(0)
            masks[3, w] |= bit if left < channel[1] else np.uint64(0)
            masks[4, w] |= bit if right < channel[1] else np.uint64(0)
        else:
            _set_bit_range(masks, 0, k, t)
            if left == 0.0:
                _set_bit_range(masks, 1, k, t)
            if right == 0.0:
                _set_bit_range(masks, 2, k, t)
            if channel[1] > channel[0]:
                if left < channel[1]:
                    _set_bit_range(masks, 3, k, t)
                if right < channel[1]:
                    _set_bit_range(masks, 4, k, t)


@kernel(overloads=("i16[2]*2", "f64[2]*2"), cache=True, nogil=True)
def _mass(a, b):
    """Sum the same bottleneck assignments on either exact dyadic units or doubles."""
    errors = correct = np.int64(0)
    for t in range(a.shape[1]):
        x, y = a[0, t], b[0, t]
        loss = min(max(x, b[1, t]), max(a[1, t], y))
        errors += loss if min(x, y) >= 0 else 0
        correct += max(min(a[2, t], b[3, t]), min(a[3, t], b[2, t]))
    return errors, correct


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _loss(i, j, masks, fixed, full, channel, cutoff, overlap_lb):
    """Expected mismatch and informative mass, or zero support if a bound suffices.

    A mask records whether either assignment still passes each conflict threshold.
    Summing the two layers gives a lower bound on the conflict mass. This screening
    never approximates the score of a pair that could affect either leading rate.
    """
    low, high, support, compact = channel
    if support >= 0.0 or (cutoff < 1.0 and masks.shape[2] > 0):
        overlap = weak = strong = np.int64(0)
        p, q = masks[i], masks[j]
        if overlap_lb > 0 and support >= 0.0 and high == low and low >= 0.5 * support:
            # With one positive conflict value and fixed Q, the rate increases
            # with joint raw coverage at fixed correct count. Check the best
            # possible rate before loading either donor's observation words.
            for w in range(p.shape[1]):
                weak += np.int64(popcount((p[1, w] & q[2, w]) | (p[2, w] & q[1, w])))
            lower = max(overlap_lb, weak)
            if (low * (lower - weak) + 0.5) / (support * lower + 1.0) > cutoff:
                return 0.0, 0.0
            for w in range(p.shape[1]):
                overlap += np.int64(popcount(p[0, w] & q[0, w]))
        else:
            for w in range(p.shape[1]):
                overlap += np.int64(popcount(p[0, w] & q[0, w]))
                weak += np.int64(popcount((p[1, w] & q[2, w]) | (p[2, w] & q[1, w])))
                if high > low:
                    strong += np.int64(popcount((p[3, w] & q[4, w]) | (p[4, w] & q[3, w])))
        lower = low * (overlap - weak) + (high - low) * (overlap - strong)
        if support >= 0.0:
            return lower, support * overlap
        if (lower + 0.5) / (overlap + 1.0) >= cutoff:
            return 0.0, 0.0
    if compact:
        loss_i, good_i = _mass(fixed[i], fixed[j])
        return loss_i / _UNIT, (loss_i + good_i) / _UNIT
    loss, good = _mass(full[i], full[j])
    return loss, loss + good


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _record(c, p, q, loss, known, bins, dyad, results):
    pair, best, second, containing, overlap, mismatch, residual, callable_bins = results
    mis = max(0.0, loss - dyad[c, p, D_LONGEST_TRACT] - dyad[c, q, D_LONGEST_TRACT])
    rate = (loss + 0.5) / (known + 1.0)
    for donor in (p, q):
        if containing[c, donor] >= 2.0:
            residual[c, donor] = mis
            callable_bins[c, donor] = known
        else:
            residual[c, donor] = min(residual[c, donor], mis)
            callable_bins[c, donor] = min(callable_bins[c, donor], known)
        containing[c, donor] = min(containing[c, donor], rate)
    if rate < best[c]:
        second[c], best[c] = best[c], rate
        pair[c, 0], pair[c, 1] = max(p, q), min(p, q)
        overlap[c] = known / bins
        mismatch[c] = loss / known
    elif rate < second[c]:
        second[c] = rate


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _candidate_bound(inc, diploid, child, minimum, hemi):
    # A partner with x complete bins can hide at most child-x of this donor's
    # mismatch mass. The denominator is at most min(x, diploid)+hemi+1.
    # Until x=child-inc this lower bound decreases, then it increases. Keep
    # the same conservative coverage bound at an omitted boundary as for
    # definite observations, even when incomplete markers permit less overlap.
    x = max(child - inc, minimum)
    unavoidable = max(0.0, inc - (child - x))
    return (unavoidable + 0.5) / (min(diploid, x) + hemi + 1.0)


@kernel(
    overloads="i64, i16[3], (i64[1]*2, f64[1]*2), uni(f64, 4), i32[2], f64[3], i32[2]*2, i64, "
              "(i32[2], f64[1]*2, f64[2], f64[1]*2, f64[2]*2)",
    cache=True,
    nogil=True,
)
def _scan_phase2_row(c, raw, evidence, channel, jump, dyad, diploid, hemi, cap, results):
    """Score a bounded shortlist, then every competitive extra up to the expansion budget."""
    n, bins, _ = raw.shape
    pair, best, second, containing, overlap, mismatch, residual, callable_bins = results
    exact = n - 1 <= cap
    if exact:
        cand = np.empty(n, np.int32)
        m_c = 0
        for j in range(n):
            if diploid[c, j] + hemi[c, j] > 0:
                cand[m_c] = j
                m_c += 1
        bound = 2.0
    else:
        cand, m_c, bound = _select_candidates(dyad, c, n, max(1, bins), cap)
    # Only a genuinely capped search may skip uncompetitive initial pairs.
    # The anchor pass still minimizes all three statistics over *every* rival.
    bounded = False
    if not exact:
        eligible = 0
        for j in range(n):
            eligible += int(diploid[c, j] + hemi[c, j] > 0)
        bounded = eligible > cap
    extra_cap = max(cap, 256)
    rows = m_c if exact or cap < 3 else min(n, m_c + extra_cap)
    masks, fixed, values = _scratch(rows, bins, channel, not exact)
    # Seed a fixed bound with a few low-error donors, omitting a whole split
    # group. The bound is for work only. Every remaining pair gets the same
    # test, so the recorded search effort does not depend on sample order.
    # Eight donors give at most 28 exact seeds for 8128 pairs at the default cap.
    seed = np.zeros(m_c, np.bool_)
    if bounded and channel[2] < 0.0 and m_c > 8:
        rates = np.empty(m_c)
        for ii in range(m_c):
            p = cand[ii]
            rates[ii] = (dyad[c, p, D_INCOMPATIBLE] + 0.5) / (dyad[c, p, D_KNOWN] + 1.0)
        boundary = np.sort(rates)[8]
        for ii in range(m_c):
            seed[ii] = rates[ii] < boundary
    scored = 0
    for ii in range(m_c):
        p = np.int64(cand[ii])
        _profile(c, p, raw, evidence, channel, jump, masks[ii], fixed[ii], values[ii])
        if seed[ii]:
            for jj in range(ii):
                if seed[jj]:
                    loss, known = _loss(ii, jj, masks, fixed, values, channel, 2.0, 0)
                    if known > 0.0:
                        _record(c, p, np.int64(cand[jj]), loss, known, bins, dyad, results)
                        scored += 1
    cutoff = second[c]
    for ii in range(m_c):
        p = np.int64(cand[ii])
        for jj in range(ii):
            if seed[ii] and seed[jj]:
                continue
            q = np.int64(cand[jj])
            loss, known = _loss(ii, jj, masks, fixed, values, channel, cutoff, 0)
            if known > 0.0:
                _record(c, p, q, loss, known, bins, dyad, results)
                scored += 1

    rem_bound = 2.0
    n_ext_scored = 0
    if not exact and cap >= 3:
        in_cand = np.zeros(n, np.uint8)
        for ii in range(m_c):
            in_cand[cand[ii]] = np.uint8(1)
        c_dip = 0
        for t in range(bins):
            c_dip += int(min(raw[c, t, 0], raw[c, t, 1]) >= 0)
        min_dip = c_dip
        n_excl_obs = 0
        for j in range(n):
            if diploid[c, j] + hemi[c, j] > 0:
                if 0.5 / (diploid[c, j] + hemi[c, j] + 1.0) < second[c]:
                    min_dip = min(min_dip, diploid[c, j])
                if not in_cand[j]:
                    n_excl_obs += 1
        if n_excl_obs > 0:
            h_cap = min(n_excl_obs, extra_cap)
            h_e = np.empty(h_cap, np.int32)
            h_lb = np.empty(h_cap, np.float64)
            n_use = 0
            n_ext = 0
            min_evicted_lb = 2.0
            for j in range(n):
                if in_cand[j] or diploid[c, j] + hemi[c, j] == 0:
                    continue
                inc_j = dyad[c, j, D_INCOMPATIBLE]
                lb_j = _candidate_bound(inc_j, diploid[c, j], c_dip, min_dip, hemi[c, j])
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
                for ei in range(n_use):
                    # A tied lower-bound group must use one common cutoff,
                    # including pairs formed within the group itself.
                    if ei == 0 or h_lb[ei] != h_lb[ei - 1]:
                        cutoff = second[c]
                    if h_lb[ei] >= cutoff:
                        break
                    q = np.int64(h_e[ei])
                    n_ext_scored += 1
                    ii = m_c + ei
                    _profile(c, q, raw, evidence, channel, jump, masks[ii], fixed[ii], values[ii])
                    eq = dyad[c, q, D_INCOMPATIBLE]
                    mq = dyad[c, q, D_KNOWN] - eq
                    for jj in range(ii):
                        p = np.int64(cand[jj]) if jj < m_c else np.int64(h_e[jj - m_c])
                        ep = dyad[c, p, D_INCOMPATIBLE]
                        mp = dyad[c, p, D_KNOWN] - ep
                        loss_lb = max(0.0, ep - (c_dip - diploid[c, q]), eq - (c_dip - diploid[c, p]))
                        good_ub = min(mp, mq) + min(hemi[c, p], hemi[c, q])
                        if (loss_lb + 0.5) / (loss_lb + good_ub + 1.0) >= cutoff:
                            continue
                        overlap_lb = diploid[c, p] + diploid[c, q] - c_dip
                        loss, known = _loss(ii, jj, masks, fixed, values, channel, cutoff, overlap_lb)
                        if known > 0.0:
                            _record(c, p, q, loss, known, bins, dyad, results)
                            scored += 1
                if n_ext > n_use:
                    rem_bound = min_evicted_lb
    elif not exact and bound < 2.0:
        rem_bound = bound
    if second[c] >= 2.0 or best[c] == second[c] or best[c] >= rem_bound:
        pair[c, 0] = pair[c, 1] = -1
        best[c] = min(best[c], rem_bound)
        overlap[c] = mismatch[c] = 0.0
    elif rem_bound < second[c]:
        second[c] = rem_bound
    return m_c + n_ext_scored, scored


@kernel(
    overloads="i64, i16[3], (i64[1]*2, f64[1]*2), uni(f64, 4), i32[2], f64[3], i32[2]*2, i32[1]*4, f64[2]*3",
    cache=True,
    nogil=True,
)
def _scan_anchor_tile(
    ti, raw, evidence, channel, jump, dyad, diploid, hemi, tile_f, tile_lo, tile_hi, anc_idx,
    containing, residual, callable_bins,
):
    """Exact containing error, minimum residual and minimum positive callable mass for every used anchor."""
    f = np.int64(tile_f[ti])
    start = tile_lo[ti]
    size = tile_hi[ti] - start
    masks, fixed, values = _scratch(size + 1, raw.shape[1], channel, False)
    for t in range(size):
        a = np.int64(anc_idx[start + t])
        _profile(f, a, raw, evidence, channel, jump, masks[t], fixed[t], values[t])
    for q in range(len(raw)):
        if diploid[f, q] + hemi[f, q] == 0:
            continue
        masks[size].fill(np.uint64(0))
        _profile(f, q, raw, evidence, channel, jump, masks[size], fixed[size], values[size])
        for t in range(size):
            a = anc_idx[start + t]
            if q == a:
                continue
            loss, known = _loss(t, size, masks, fixed, values, channel, 2.0, 0)
            if known <= 0.0:
                continue
            mis = max(0.0, loss - dyad[f, a, D_LONGEST_TRACT] - dyad[f, q, D_LONGEST_TRACT])
            rate = (loss + 0.5) / (known + 1.0)
            if containing[f, a] >= 2.0:
                residual[f, a], callable_bins[f, a] = mis, known
            else:
                residual[f, a] = min(residual[f, a], mis)
                callable_bins[f, a] = min(callable_bins[f, a], known)
            containing[f, a] = min(containing[f, a], rate)


@kernel(overloads=OVERLOADS["scan.scan"], cache=True, nogil=True, parallel=True)
def scan(evidence, raw, ends, candidate_cap=TRIO_SCAN_CANDIDATE_CAP, search_counts=None):
    """All ordered dyads, best donor pairs and their reverse and single-donor anchors.

    N samples, B bins. With P = min(N, M + max(256,M)) and M the fixed
    candidate budget, O(N² B + N P² B) time, O(N²) results and O(P B)
    scratch per worker. The final pass has at most 3N distinct anchors.
    All three passes use the same conflict and affirmative masses.
    """
    n, bins, _ = raw.shape
    cap = max(0, candidate_cap)
    pair = np.full((n, 2), -1, np.int32)
    best = np.full(n, 2.0)
    second = np.full(n, 2.0)
    containing = np.full((n, n), 2.0)
    overlap = np.zeros(n)
    mismatch = np.zeros(n)
    residual = np.zeros((n, n))
    callable_bins = np.zeros((n, n))
    dyad = np.zeros((n, n, 9))
    diploid = np.zeros((n, n), np.int32)
    hemi = np.zeros((n, n), np.int32)
    channel = _channel(evidence)
    jump = _repeated_evidence(raw, ends, evidence, channel)
    results = pair, best, second, containing, overlap, mismatch, residual, callable_bins
    for c in prange(n):
        _scan_phase1_row(np.int64(c), raw, ends, evidence, dyad, diploid, hemi, jump)
    for c in prange(n):
        size, scored = _scan_phase2_row(
            np.int64(c), raw, evidence, channel, jump, dyad, diploid, hemi, np.int64(cap), results,
        )
        if search_counts is not None:
            observed_count = np.sum(dyad[c, :, D_KNOWN] > 0)
            search_counts[c, 0] = observed_count if n - 1 <= cap else size
            search_counts[c, 1] = scored
            search_counts[c, 2] = int(observed_count > cap)
    if n - 1 <= cap:
        return pair, dyad, best, second, containing, mismatch, overlap, residual, callable_bins
    b_safe = max(1, bins)
    # Phase 3: exact tiled O(N^2 B) anchor refinement for the <= 2 N reverse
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
        for ti in prange(n_tiles):
            _scan_anchor_tile(
                np.int64(ti), raw, evidence, channel, jump, dyad, diploid, hemi,
                tile_f, tile_lo, tile_hi, anc_idx, containing, residual, callable_bins,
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
        hetero = min(
            d[c, p, D_DONOR_HET] / max(1, d[c, p, D_KNOWN]),
            d[c, q, D_DONOR_HET] / max(1, d[c, q, D_KNOWN]),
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
        x[c, X_COPARENT_LINK] = gap_w * _linked_support(pair, vote, c, p, q)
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


@kernel(overloads=(), cache=True, nogil=True)
def _transmission_conflicts(raw, ends, evidence, child, donor, level):
    """Residual contradictions at one shared resolution and the next level at which they may change."""
    conflicts = components = start = 0
    stop = 1.0
    for end in ends:
        left = right = 0
        previous = a0 = b0 = -1
        for k in range(start, end):
            a, b = raw[child, k]
            u, v = raw[donor, k]
            if min(a, b, u, v) < 0:
                continue
            if previous >= 0:
                # Keeping a trajectory identity requires agreement at both endpoints.
                # This is a phase alignment cost, never a called crossover.
                aa = max(conflict(evidence, previous, a, a0), conflict(evidence, k, a, a0))
                bb = max(conflict(evidence, previous, b, b0), conflict(evidence, k, b, b0))
                ab = max(conflict(evidence, previous, a, b0), conflict(evidence, k, a, b0))
                ba = max(conflict(evidence, previous, b, a0), conflict(evidence, k, b, a0))
                for point in (aa, bb, ab, ba):
                    if level < point < stop:
                        stop = point
                direct = int(aa > level) + int(bb > level)
                crossed = int(ab > level) + int(ba > level)
                # The two possible assignments have symmetric transition costs. On
                # a tie either previous path can reach either current copy optimally.
                if direct == crossed:
                    left = right = min(left, right)
                elif crossed < direct:
                    left, right = right, left
            previous, a0, b0 = k, a, b

            # Only charge a contradiction if the other copy has affirmative evidence.
            # Disagreement on both copies challenges kinship equally in both directions.
            reject_a = min(conflict(evidence, k, a, u), conflict(evidence, k, a, v))
            reject_b = min(conflict(evidence, k, b, u), conflict(evidence, k, b, v))
            accept_a = 1.0 - max(match(evidence, k, a, u), match(evidence, k, a, v))
            accept_b = 1.0 - max(match(evidence, k, b, u), match(evidence, k, b, v))
            if accept_b < reject_a:
                left += int(accept_b <= level < reject_a)
                if level < reject_a:
                    stop = min(stop, accept_b if level < accept_b else reject_a)
            if accept_a < reject_b:
                right += int(accept_a <= level < reject_b)
                if level < reject_b:
                    stop = min(stop, accept_a if level < accept_a else reject_b)
        loss = min(left, right)
        conflicts += loss
        components += int(loss > 0)
        start = end
    return conflicts, components, stop


@kernel(overloads=OVERLOADS["scan.direction_conflicts"], cache=True, nogil=True, parallel=True)
def direction_conflicts(raw, ends, evidence, children, donors):
    """Require a strict majority of the resolution continuum to challenge a marginal direction.

    The threshold is common to both directions. Integrate the piecewise constant
    decision exactly, stopping when the remaining mass cannot affect the result.
    The breakpoints depend on the distinct SNP counts, independent of panel length.
    """
    flag = np.empty(len(children), np.bool_)
    for i in prange(len(children)):
        c, p = children[i], donors[i]
        level = challenge = 0.0
        while challenge <= 0.5 and level - challenge < 0.5:
            bins, components, end = _transmission_conflicts(raw, ends, evidence, c, p, level)
            other_bins, other_components, reverse_end = _transmission_conflicts(raw, ends, evidence, p, c, level)
            stop = min(end, reverse_end)
            if other_bins < bins and other_components < components:
                challenge += stop - level
            level = stop
        flag[i] = challenge > 0.5
    return flag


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
