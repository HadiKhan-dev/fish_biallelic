"""Reference-order junctions in the recombination map.

The pipeline assumes that reference order is meiotic order. Where it is not (misplaced or misassembled contigs,
inversions), about half of all meioses change transmitted homologue at the junction, and the map reports these
real transmission changes as crossover pile-ups. Without a breakpoint table no call, exposure or map value
changes; this module adds:

* Supplied order breakpoints (family_phase.breakpoints; 1-based inclusive bp). The discontinuity lies somewhere
  inside each interval. Painting and phase are rigid inside a painting bin, so the sites of every painting bin
  overlapping the interval leave the map axis and the component is split there: every reset rule keys on
  component changes, so no shared-orientation tract, exposure or call crosses the interval. A reversed segment's
  two ends are breakpoints and calls inside it are flagged. Positions stay in reference coordinates.
* Bin-honest call intervals: a call whose flanking supported markers straddle a painting-bin edge is reported
  with the two bins that share the edge (a change inside either bin is placed at that edge). Calls, counts and
  the map are unchanged.
* A truth-free junction detector, reported as a table; it never masks. Calls are grouped into loci by
  persistent peaks of the summed triangular call densities. For each meiosis decidable across a locus, y = parity of its calls there.
  y = s XOR f: s ~ Bernoulli(q) is a real change of transmitted homologue across the locus, f (prior 1/2, one per
  parent) a frame flip of the parent shared by all its children. Ordinary recombination, hotspots included,
  bounds q by a ceiling h (a point hotspot plus the background map rate across the locus); a junction does not.
  Mixing statistic: log sup_q L(q) - log sup_{q<=h} L(q) (all-or-none patterns are explained by f). The two
  ends of a displaced or inverted segment switch in the same meioses: the pairing statistic compares y at a
  second locus predicted from the first (up to a discordance probability e) with independent switching there,
  takes the smaller of the two directions and subtracts the log of the larger of the number of possible locus pairs and the genetic-span reference.
  Likelihood ratios are conditional on the calls, not calibrated posterior odds. Under the explicit convention
  reversal (the ``reverse`` argument; core.ties) the report's exact ties (best paired locus, profile
  maximum on the switch grid, nearest supplied breakpoint) go to the last candidate instead of the first; the
  positive-score and flag thresholds are kept.
"""

from __future__ import annotations

import heapq
import math
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.recombination import JunctionLocus
from ...core.kernels import kernel, overload_table
from ...core.positions import coordinate_order
from ...core.ties import conv_argmax
from ..shared.recombination import haldane_fraction
from .map import _ro
from .parameters import DISCORDANCE_GRID_SPEC, SWITCH_GRID_SPEC, JunctionParameters

if TYPE_CHECKING:
    from typing import TypedDict

    class _Locus(TypedDict):
        left: int
        right: int
        first: float
        last: float
        members: list[tuple[int, int]]
        parent_count: int
        odd: NDArray[np.uint8]
        decidable: NDArray[np.bool_]


REVERSED_SEGMENT = "reversed_segment"

# Instantiate the fixed inclusive profile specifications from the parameter module.
SWITCH_GRID = np.linspace(*SWITCH_GRID_SPEC)
# Derive DISCORDANCE_GRID directly from SWITCH_GRID when aligned so shared points are bit-identical
# (prevents 1-ULP false positive pairing_log_lr when k_discordant == k_here).
if SWITCH_GRID_SPEC == (0.001, 0.5, 500) and DISCORDANCE_GRID_SPEC == (0.005, 0.25, 50):
    DISCORDANCE_GRID = SWITCH_GRID[4:250:5].copy()
else:
    DISCORDANCE_GRID = np.linspace(*DISCORDANCE_GRID_SPEC)

_LOG2 = math.log(2.0)
_INV_PHI = 0.5 * (math.sqrt(5.0) - 1.0)
_GOLDEN_ITERS = 32
_PAIR_CACHE_MAX_BITS = 11  # <= 2048 direct-mapped (n, m) rows (~8.6 MiB cap independent of d_max).
# Fixed genetic grid spacing (Morgans, 0.5 cM) for chromosome-wide pairing multiplicity correction (D10-33).
_BONFERRONI_GRID_MORGANS = 0.005
# Legacy optional cap retained for explicit callers; default pairing is exact deduplicated branch-and-bound (D10-34).
_MAX_PAIRING_LOCI = 512

_SWITCH_LOG_P_1D = np.ascontiguousarray(np.log(SWITCH_GRID), dtype=np.float64)
_SWITCH_LOG_1MP_1D = np.ascontiguousarray(np.log1p(-SWITCH_GRID), dtype=np.float64)
_DISCORDANCE_LOG_P_1D = np.ascontiguousarray(np.log(DISCORDANCE_GRID), dtype=np.float64)
_DISCORDANCE_LOG_1MP_1D = np.ascontiguousarray(np.log1p(-DISCORDANCE_GRID), dtype=np.float64)
_SWITCH_LOG_P = _SWITCH_LOG_P_1D[:, None]
_SWITCH_LOG_1MP = _SWITCH_LOG_1MP_1D[:, None]
_DISCORDANCE_LOG_P = _DISCORDANCE_LOG_P_1D[:, None]
_DISCORDANCE_LOG_1MP = _DISCORDANCE_LOG_1MP_1D[:, None]
_DISC_SUBSET_OF_SWITCH = bool(
    DISCORDANCE_GRID.size > 0
    and SWITCH_GRID.size > 0
    and np.all(np.isin(DISCORDANCE_GRID, SWITCH_GRID))
    and float(SWITCH_GRID.min()) > 0.0
    and float(SWITCH_GRID.max()) == 0.5
)


_OVERLOADS = overload_table(
    {
        "_build_pairing_index": "u64[2]*2, i64[1]*2",
        "_canonicalize_and_bounds": "u64[2]*2, i64[1], f64",
        "_decidable_matrix": "f64[1]:ro*2, f64[2]:ro, i64[1]:ro",
        "_pack_parent_bits": "b[2], u8[2], i64[1]*3",
        "_pairing_best_sparse": "u64[2]*2, i64[1]*16, f64[1]*6, i64*3, b",
        "_pairing_scores_dense": "u64[2]*2, i64[1], f64[1]*4, i64*3, b*2",
        "_pairing_self_scores": "u64[2]*2, i64[1]*2, f64[1]*4, i64*3",
    }
)


def breakpoint_intervals(breakpoints):
    """Supplied breakpoint intervals plus both ends of every reversed segment."""
    order, reversed_segments, _ = breakpoints
    intervals = [(int(start), int(end)) for start, end in order]
    for start, end in reversed_segments:
        intervals += [(int(start), int(start)), (int(end), int(end))]
    return intervals


def split_at_breakpoints(
    positions: NDArray[np.int64],
    components: NDArray[np.int32],
    breakpoints: tuple[NDArray[np.int64], NDArray[np.int64], tuple[str, ...]],
    bin_edges: Sequence[NDArray[np.int64]],
) -> tuple[np.ndarray, np.ndarray, int]:
    """(segment ids int32 [L], segment -> component int32, masked sites) of the axis split at breakpoints.

    Sites inside a breakpoint interval, or inside a painting bin overlapping it, get segment -1; a new segment
    starts after each excluded zone. Segment ids are consecutive in axis order.
    """
    intervals = breakpoint_intervals(breakpoints)
    n_pos = len(positions)
    nonempty = [edges for edges in bin_edges if len(edges) > 0]
    nonempty_ordered = sorted(nonempty, key=lambda e: (int(e[0]), int(e[-1])))
    disjoint_bins = all(int(e[0]) <= int(e[-1]) for e in nonempty_ordered) and all(
        int(nonempty_ordered[idx - 1][-1]) <= int(nonempty_ordered[idx][0]) for idx in range(1, len(nonempty_ordered))
    )
    if disjoint_bins:
        c_starts = [int(e[0]) for e in nonempty_ordered]
        c_ends = [int(e[-1]) for e in nonempty_ordered]
    los: list[int] = []
    his: list[int] = []
    cuts: list[int] = []
    for start, end in intervals:
        lo, hi = int(start), int(end) + 1
        if nonempty_ordered:
            if disjoint_bins:
                # For disjoint sorted components, only the first component with end > lo can move lo left
                # and only the last component with start < hi can move hi right; expansion never crosses into
                # another component because edges[first] >= edges[0] and edges[last] <= edges[-1].
                c_lo = bisect_right(c_ends, lo)
                c_hi = bisect_left(c_starts, hi) - 1
                if c_lo <= c_hi:
                    e_lo = nonempty_ordered[c_lo]
                    first = max(int(np.searchsorted(e_lo, lo, side="right")) - 1, 0)
                    e_hi = nonempty_ordered[c_hi]
                    last = min(int(np.searchsorted(e_hi, hi, side="left")), len(e_hi) - 1)
                    lo = min(lo, int(e_lo[first]))
                    hi = max(hi, int(e_hi[last]))
            else:
                for edges in nonempty:
                    if edges[0] < hi and edges[-1] > lo:
                        first = max(int(np.searchsorted(edges, lo, side="right")) - 1, 0)
                        last = min(int(np.searchsorted(edges, hi, side="left")), len(edges) - 1)
                        lo, hi = min(lo, int(edges[first])), max(hi, int(edges[last]))
        if lo < hi:
            los.append(lo)
            his.append(hi)
        cuts.append(hi)
    if los and n_pos > 0:
        lo_arr = np.asarray(los, dtype=np.int64)
        hi_arr = np.asarray(his, dtype=np.int64)
        diff = np.zeros(n_pos + 1, dtype=np.int64)
        is_sorted = n_pos <= 1 or bool(np.all(positions[1:] >= positions[:-1]))
        if is_sorted:
            np.add.at(diff, np.searchsorted(positions, lo_arr, side="left"), 1)
            np.add.at(diff, np.searchsorted(positions, hi_arr, side="left"), -1)
            excluded = np.cumsum(diff[:-1]) > 0
        else:
            order = np.argsort(positions, kind="mergesort")
            pos_sorted = positions[order]
            np.add.at(diff, np.searchsorted(pos_sorted, lo_arr, side="left"), 1)
            np.add.at(diff, np.searchsorted(pos_sorted, hi_arr, side="left"), -1)
            excluded = np.empty(n_pos, dtype=bool)
            excluded[order] = np.cumsum(diff[:-1]) > 0
    else:
        excluded = np.zeros(n_pos, dtype=bool)
    counter = (
        np.searchsorted(np.sort(np.asarray(cuts, dtype=np.int64)), positions, side="right")
        if cuts
        else np.zeros(n_pos, dtype=np.int64)
    )
    in_component = components >= 0
    valid = in_component & ~excluded
    masked = int(np.sum(excluded & in_component))
    segments = np.full(len(positions), -1, dtype=np.int32)
    idx = np.flatnonzero(valid)
    if len(idx) == 0:
        return segments, np.zeros(0, dtype=np.int32), masked
    key = components[idx].astype(np.int64) * (len(cuts) + 1) + counter[idx]
    new_seg = np.empty(len(idx), dtype=bool)
    new_seg[0] = True
    new_seg[1:] = key[1:] != key[:-1]
    origin = components[idx[new_seg]].astype(np.int32)
    segments[idx] = np.cumsum(new_seg, dtype=np.int32) - 1
    return segments, origin, masked


def in_reversed_segment(crossovers, breakpoints):
    """bool (n,): whether each called crossover lies inside a supplied reversed segment."""
    rows = np.asarray(crossovers, dtype=np.float64)
    n = len(rows)
    if breakpoints is None or len(breakpoints[1]) == 0 or n == 0:
        return np.zeros(n, dtype=bool)
    segments = np.asarray(breakpoints[1], dtype=np.int64)
    starts = segments[:, 0].astype(np.float64)
    ends = segments[:, 1].astype(np.float64)
    order = np.argsort(starts, kind="mergesort")
    starts = starts[order]
    pref_max = np.maximum.accumulate(ends[order])
    left = rows[:, 0]
    right = rows[:, 1]
    idx = np.searchsorted(starts, left, side="right") - 1
    safe = np.maximum(idx, 0)
    return (idx >= 0) & (starts[safe] <= left) & (right <= pref_max[safe])


def mixture_terms(counts, grid):
    """(grid, rows) terms log(1/2 p^k (1-p)^(n-k) + 1/2 p^(n-k) (1-p)^k) for (k, n) rows."""
    counts = np.asarray(counts, dtype=np.float64).reshape(-1, 2)
    n = counts[:, 1][None, :]
    k = np.minimum(counts[:, 0], counts[:, 1] - counts[:, 0])[None, :]
    nk = n - k
    if grid is SWITCH_GRID:
        log_p, log_1mp = _SWITCH_LOG_P, _SWITCH_LOG_1MP
        same = k * log_p + nk * log_1mp
        flipped = nk * log_p + k * log_1mp
    elif grid is DISCORDANCE_GRID:
        log_p, log_1mp = _DISCORDANCE_LOG_P, _DISCORDANCE_LOG_1MP
        same = k * log_p + nk * log_1mp
        flipped = nk * log_p + k * log_1mp
    else:
        p = np.asarray(grid, dtype=np.float64)[:, None]
        if p.size and float(p.min()) > 0.0 and float(p.max()) < 1.0:
            log_p = np.log(p)
            log_1mp = np.log1p(-p)
            same = k * log_p + nk * log_1mp
            flipped = nk * log_p + k * log_1mp
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                log_p = np.log(p)
                log_1mp = np.log1p(-p)
                same = np.where(k > 0.0, k * log_p, 0.0) + np.where(nk > 0.0, nk * log_1mp, 0.0)
                flipped = np.where(nk > 0.0, nk * log_p, 0.0) + np.where(k > 0.0, k * log_1mp, 0.0)
    terms = np.logaddexp(same, flipped) - math.log(2.0)
    if counts.shape[0]:
        single = counts[:, 1] == 1.0
        if np.any(single):
            terms[:, single] = -math.log(2.0)
        zero = counts[:, 1] == 0.0
        if np.any(zero):
            terms[:, zero] = 0.0
    return terms


@kernel(overloads=_OVERLOADS["_decidable_matrix"], cache=True, nogil=True)
def _decidable_matrix(firsts, lasts, callable_spans, callable_offsets):
    """bool [J, E]: whether edge e has a callable span covering [firsts[j], lasts[j]].

    Uses an O(J + spans_e) two-pointer scan whenever loci are ordered and an edge's spans are
    strictly disjoint and sorted (always true for follow_chain outputs), falling back to an exact
    scan otherwise.
    """
    n_loci = len(firsts)
    n_edges = len(callable_offsets) - 1
    out = np.zeros((n_loci, n_edges), dtype=np.bool_)
    if n_loci == 0 or n_edges == 0:
        return out
    loci_sorted = not math.isnan(firsts[0])
    if loci_sorted:
        for j in range(1, n_loci):
            fj = firsts[j]
            if math.isnan(fj) or fj < firsts[j - 1]:
                loci_sorted = False
                break
    for edge in range(n_edges):
        s0 = callable_offsets[edge]
        s1 = callable_offsets[edge + 1]
        if s0 == s1:
            continue
        disjoint_sorted = loci_sorted
        if disjoint_sorted:
            a0 = callable_spans[s0, 0]
            a1 = callable_spans[s0, 1]
            if math.isnan(a0) or math.isnan(a1) or a1 < a0:
                disjoint_sorted = False
            else:
                for sp in range(s0 + 1, s1):
                    b0 = callable_spans[sp, 0]
                    b1 = callable_spans[sp, 1]
                    if math.isnan(b0) or math.isnan(b1) or b0 <= callable_spans[sp - 1, 1] or b1 < b0:
                        disjoint_sorted = False
                        break
        if disjoint_sorted:
            sp = s0
            for j in range(n_loci):
                f = firsts[j]
                l = lasts[j]
                while sp < s1 and callable_spans[sp, 1] < f:
                    sp += 1
                if sp < s1 and callable_spans[sp, 0] <= f and callable_spans[sp, 1] >= l:
                    out[j, edge] = True
        else:
            # O((m + J) log m) exact fallback: sort non-NaN spans by start, build prefix-max end, binary search.
            valid_m = 0
            for sp in range(s0, s1):
                if not (math.isnan(callable_spans[sp, 0]) or math.isnan(callable_spans[sp, 1])):
                    valid_m += 1
            if valid_m == 0:
                continue
            sp_s = np.empty(valid_m, np.float64)
            sp_e = np.empty(valid_m, np.float64)
            pos = 0
            for sp in range(s0, s1):
                a0 = callable_spans[sp, 0]
                a1 = callable_spans[sp, 1]
                if not (math.isnan(a0) or math.isnan(a1)):
                    sp_s[pos] = a0
                    sp_e[pos] = a1
                    pos += 1
            order = np.argsort(sp_s, kind="mergesort")
            srt_s = np.empty(valid_m, np.float64)
            pref_e = np.empty(valid_m, np.float64)
            running = -np.inf
            for idx in range(valid_m):
                oi = order[idx]
                srt_s[idx] = sp_s[oi]
                ev = sp_e[oi]
                if ev > running:
                    running = ev
                pref_e[idx] = running
            for j in range(n_loci):
                f = firsts[j]
                l = lasts[j]
                if math.isnan(f) or math.isnan(l):
                    continue
                lo = 0
                hi = valid_m
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if srt_s[mid] <= f:
                        lo = mid + 1
                    else:
                        hi = mid
                if lo > 0 and pref_e[lo - 1] >= l:
                    out[j, edge] = True
    return out


# The pairing statistic of a locus pair: each parent decidable at both loci with n >= 2 contributes the term of its
# folded (m, n) count (m = min(k, n - k)) to three flip mixtures (n == 1 contributes constant -log(2) to every grid
# point and cancels in paired - independent). Terms are cached in a bounded direct-mapped table keyed on (n, m) so
# memory is strictly O(1) in d_max (no O(d_max^2) table).
@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _pop64(v):
    v -= (v >> np.uint64(1)) & np.uint64(0x5555555555555555)
    v = (v & np.uint64(0x3333333333333333)) + ((v >> np.uint64(2)) & np.uint64(0x3333333333333333))
    v = (v + (v >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int64((v * np.uint64(0x0101010101010101)) >> np.uint64(56))


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _mix_term_scalar(m, n, lp, l1mp):
    nk = n - m
    a = m * lp + nk * l1mp
    b = nk * lp + m * l1mp
    if a >= b:
        return a + math.log1p(math.exp(b - a)) - _LOG2
    return b + math.log1p(math.exp(a - b)) - _LOG2


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _eval_mix_sum(c_n, c_m, rows, p):
    lp = math.log(p)
    l1mp = math.log1p(-p)
    total = 0.0
    for idx in range(rows):
        total += _mix_term_scalar(c_m[idx], c_n[idx], lp, l1mp)
    return total


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _golden_max_mix(c_n, c_m, rows, lo, hi, val_lo, val_hi):
    """Maximize the 1D mixture log-likelihood on [lo, hi] via golden-section search (D10-35)."""
    best_val = val_lo if val_lo >= val_hi else val_hi
    if hi <= lo:
        return best_val
    a = lo
    b = hi
    span = b - a
    c = b - _INV_PHI * span
    d = a + _INV_PHI * span
    fc = _eval_mix_sum(c_n, c_m, rows, c)
    fd = _eval_mix_sum(c_n, c_m, rows, d)
    for _ in range(_GOLDEN_ITERS):
        if fc >= fd:
            b = d
            d = c
            fd = fc
            c = b - _INV_PHI * (b - a)
            fc = _eval_mix_sum(c_n, c_m, rows, c)
        else:
            a = c
            c = d
            fc = fd
            d = a + _INV_PHI * (b - a)
            fd = _eval_mix_sum(c_n, c_m, rows, d)
    if fc > best_val:
        best_val = fc
    if fd > best_val:
        best_val = fd
    fm = _eval_mix_sum(c_n, c_m, rows, 0.5 * (a + b))
    if fm > best_val:
        best_val = fm
    return best_val


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _eval_mix_deriv(c_n, c_m, rows, p):
    """Exact first derivative d/dp of the 1D flip-mixture log-likelihood at p in (0, 0.5)."""
    lp = math.log(p)
    q = 1.0 - p
    lq = math.log(q)
    inv_p = 1.0 / p
    inv_q = 1.0 / q
    deriv = 0.0
    for idx in range(rows):
        n = c_n[idx]
        m = c_m[idx]
        nk = n - m
        if m == nk:
            deriv += m * (inv_p - inv_q)
        else:
            a = m * lp + nk * lq
            b = nk * lp + m * lq
            r = math.exp(b - a)
            w = 1.0 / (1.0 + r)
            deriv += w * (m * inv_p - nk * inv_q) + (1.0 - w) * (nk * inv_p - m * inv_q)
    return deriv


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _refine_grid_max(c_n, c_m, rows, sums, log_p):
    """Continuously refine the global maximum of the 1D mixture log-likelihood over the grid range."""
    n_g = sums.shape[0]
    best = sums[0]
    for g in range(1, n_g):
        if sums[g] > best:
            best = sums[g]
    if n_g <= 1:
        return best
    for g in range(n_g):
        sg = sums[g]
        if (g > 0 and sg < sums[g - 1]) or (g < n_g - 1 and sg < sums[g + 1]):
            continue
        if g == 0:
            p_lo = math.exp(log_p[0])
            if _eval_mix_deriv(c_n, c_m, rows, p_lo) <= 0.0:
                continue
            val = _golden_max_mix(c_n, c_m, rows, p_lo, math.exp(log_p[1]), sums[0], sums[1])
        elif g == n_g - 1:
            p_hi = math.exp(log_p[n_g - 1])
            p_test = p_hi - 1e-7 if p_hi >= 0.5 - 1e-7 else p_hi
            if _eval_mix_deriv(c_n, c_m, rows, p_test) >= 0.0:
                continue
            val = _golden_max_mix(
                c_n, c_m, rows, math.exp(log_p[n_g - 2]), p_hi, sums[n_g - 2], sums[n_g - 1]
            )
        else:
            val = _golden_max_mix(
                c_n, c_m, rows, math.exp(log_p[g - 1]), math.exp(log_p[g + 1]), sums[g - 1], sums[g + 1]
            )
        if val > best:
            best = val
    return best


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _cache_lookup(keys, table, mask, shift, n, m, log_p, log_1mp):
    key = (np.int64(n) << np.int64(32)) | np.int64(m)
    slot = np.int64((np.uint64(key) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(shift)) & mask
    if keys[slot] != key:
        nk = n - m
        for g in range(log_p.shape[0]):
            a = m * log_p[g] + nk * log_1mp[g]
            b = nk * log_p[g] + m * log_1mp[g]
            if a >= b:
                table[slot, g] = a + math.log1p(math.exp(b - a)) - _LOG2
            else:
                table[slot, g] = b + math.log1p(math.exp(a - b)) - _LOG2
        keys[slot] = key
    return slot


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _score_pair_bits(
    dec_bits,
    odd_bits,
    pw_off,
    first,
    second,
    c_n,
    c_h,
    c_t,
    c_d,
    disc_sums,
    sw_sums,
    sw_keys,
    sw_tbl,
    dc_keys,
    dc_tbl,
    mask,
    shift,
    sw_lp,
    sw_l1mp,
    dc_lp,
    dc_l1mp,
    positive_only,
    disc_subset,
):
    rows = 0
    has_any = False
    drop_h = False
    drop_t = False
    for p in range(len(pw_off) - 1):
        n = np.int64(0)
        k_h = np.int64(0)
        k_t = np.int64(0)
        k_d = np.int64(0)
        for w in range(pw_off[p], pw_off[p + 1]):
            both = dec_bits[first, w] & dec_bits[second, w]
            if both:
                oi = odd_bits[first, w] & both
                oj = odd_bits[second, w] & both
                n += _pop64(both)
                k_h += _pop64(oi)
                k_t += _pop64(oj)
                k_d += _pop64(oi ^ oj)
        if n >= 2:
            has_any = True
            mh = k_h if k_h <= n - k_h else n - k_h
            mt = k_t if k_t <= n - k_t else n - k_t
            md = k_d if k_d <= n - k_d else n - k_d
            if md < mh:
                drop_h = True
            if md < mt:
                drop_t = True
            c_n[rows] = n
            c_h[rows] = mh
            c_t[rows] = mt
            c_d[rows] = md
            rows += 1
        elif n == 1:
            has_any = True
    if not has_any:
        return -np.inf
    if rows == 0:
        return 0.0
    # When DISCORDANCE_GRID is a subset of SWITCH_GRID subset (0, 0.5], f(m, n; p) is non-increasing in m,
    # so paired > independent requires at least one parent with m_disc < m_here and one with m_disc < m_there.
    if positive_only and disc_subset and not (drop_h and drop_t):
        return 0.0
    n_disc = dc_lp.shape[0]
    n_sw = sw_lp.shape[0]
    for g in range(n_disc):
        disc_sums[g] = 0.0
    for idx in range(rows):
        slot = _cache_lookup(dc_keys, dc_tbl, mask, shift, c_n[idx], c_d[idx], dc_lp, dc_l1mp)
        for g in range(n_disc):
            disc_sums[g] += dc_tbl[slot, g]
    paired = _refine_grid_max(c_n, c_d, rows, disc_sums, dc_lp)
    if positive_only and n_sw > 0:
        # Exact lower-bound check: independent = max(L(here), L(there)) >= L(here, g), L(there, g)
        # summed in identical parent order without populating the full 500-point switch cache row.
        probe_mid = 49 if n_sw > 49 else (n_sw - 1)
        probe_hi = n_sw - 1
        lp0, lq0 = sw_lp[0], sw_l1mp[0]
        lpm, lqm = sw_lp[probe_mid], sw_l1mp[probe_mid]
        lph, lqh = sw_lp[probe_hi], sw_l1mp[probe_hi]
        h0 = t0 = hm = tm = hh = th = 0.0
        for idx in range(rows):
            nv = c_n[idx]
            mh = c_h[idx]
            mt = c_t[idx]
            h0 += _mix_term_scalar(mh, nv, lp0, lq0)
            t0 += _mix_term_scalar(mt, nv, lp0, lq0)
            hm += _mix_term_scalar(mh, nv, lpm, lqm)
            tm += _mix_term_scalar(mt, nv, lpm, lqm)
            hh += _mix_term_scalar(mh, nv, lph, lqh)
            th += _mix_term_scalar(mt, nv, lph, lqh)
        if h0 >= paired or t0 >= paired or hm >= paired or tm >= paired or hh >= paired or th >= paired:
            return 0.0
    for g in range(n_sw):
        sw_sums[g] = 0.0
    for idx in range(rows):
        slot = _cache_lookup(sw_keys, sw_tbl, mask, shift, c_n[idx], c_h[idx], sw_lp, sw_l1mp)
        for g in range(n_sw):
            sw_sums[g] += sw_tbl[slot, g]
    ind_h_grid = sw_sums[0]
    for g in range(1, n_sw):
        if sw_sums[g] > ind_h_grid:
            ind_h_grid = sw_sums[g]
    if positive_only and ind_h_grid >= paired:
        return 0.0
    ind_h = _refine_grid_max(c_n, c_h, rows, sw_sums, sw_lp)
    if positive_only and ind_h >= paired:
        return 0.0
    for g in range(n_sw):
        sw_sums[g] = 0.0
    for idx in range(rows):
        slot = _cache_lookup(sw_keys, sw_tbl, mask, shift, c_n[idx], c_t[idx], sw_lp, sw_l1mp)
        for g in range(n_sw):
            sw_sums[g] += sw_tbl[slot, g]
    ind_t_grid = sw_sums[0]
    for g in range(1, n_sw):
        if sw_sums[g] > ind_t_grid:
            ind_t_grid = sw_sums[g]
    if positive_only and ind_t_grid >= paired:
        return 0.0
    ind_t = _refine_grid_max(c_n, c_t, rows, sw_sums, sw_lp)
    independent = ind_h if ind_h >= ind_t else ind_t
    return paired - independent


@kernel(overloads=_OVERLOADS["_pack_parent_bits"], cache=True, nogil=True)
def _pack_parent_bits(decidable, odd, parent_offsets, parent_edges, pw_off):
    """Pack per-locus decidable and odd flags into parent-aligned uint64 word rows."""
    n_loci = decidable.shape[0]
    n_parents = len(parent_offsets) - 1
    n_words = pw_off[n_parents] if n_parents > 0 else np.int64(0)
    dec_bits = np.zeros((n_loci, n_words), np.uint64)
    odd_bits = np.zeros((n_loci, n_words), np.uint64)
    for u in range(n_loci):
        for p in range(n_parents):
            s0 = parent_offsets[p]
            s1 = parent_offsets[p + 1]
            w0 = pw_off[p]
            for rel in range(s1 - s0):
                edge = parent_edges[s0 + rel]
                if decidable[u, edge]:
                    bit = np.uint64(1) << np.uint64(rel & 63)
                    wi = w0 + (rel >> 6)
                    dec_bits[u, wi] |= bit
                    if odd[u, edge] != 0:
                        odd_bits[u, wi] |= bit
    return dec_bits, odd_bits


@kernel(overloads=_OVERLOADS["_build_pairing_index"], cache=True, nogil=True)
def _build_pairing_index(dec_bits, odd_bits, pw_off, parent_sizes):
    """Build exact minority-parity inverted index and complement-flip/missingness threshold lists.

    For parent p with d_p edges and mixed loci u, v (minority sets A_u, A_v of sizes a_u, a_v and
    non-majority counts r_u = d_p - (n_u - a_u), t_u = r_u + a_u), either A_u intersects A_v or
    |B_u intersect B_v| >= d_p - r_u - r_v; achieving m_disc < max(m_here, m_there) without shared
    minority edges strictly requires t_u + r_v > d_p or r_u + t_v > d_p. Ties (2 k == n) pick the
    side containing the lowest-index decidable edge so A is invariant under 0/1 parity flips.
    """
    m = dec_bits.shape[0]
    n_parents = len(parent_sizes)
    p_slot_off = np.empty(n_parents + 1, np.int64)
    p_slot_off[0] = 0
    for p in range(n_parents):
        p_slot_off[p + 1] = p_slot_off[p] + parent_sizes[p]
    total_slots = p_slot_off[n_parents]
    u_e_cnt = np.zeros(m, np.int64)
    e_cnt = np.zeros(total_slots, np.int64)
    u_p_cnt = np.zeros(m, np.int64)
    p_cnt = np.zeros(n_parents, np.int64)
    all1 = np.uint64(0xFFFFFFFFFFFFFFFF)
    for u in range(m):
        for p in range(n_parents):
            w0 = pw_off[p]
            w1 = pw_off[p + 1]
            n_p = np.int64(0)
            k_p = np.int64(0)
            first_odd = np.int64(-1)
            for w in range(w0, w1):
                dw = dec_bits[u, w]
                if dw:
                    if first_odd < 0:
                        lsb = dw & ((dw ^ all1) + np.uint64(1))
                        first_odd = np.int64(1) if (odd_bits[u, w] & lsb) != np.uint64(0) else np.int64(0)
                    n_p += _pop64(dw)
                    k_p += _pop64(odd_bits[u, w] & dw)
            if 0 < k_p < n_p:
                if 2 * k_p < n_p:
                    pick = np.int64(1)
                    a_p = k_p
                elif 2 * k_p > n_p:
                    pick = np.int64(0)
                    a_p = n_p - k_p
                else:
                    pick = first_odd
                    a_p = k_p
                u_p_cnt[u] += 1
                p_cnt[p] += 1
                u_e_cnt[u] += a_p
                s_base = p_slot_off[p]
                for w in range(w0, w1):
                    dw = dec_bits[u, w]
                    if not dw:
                        continue
                    pw = (odd_bits[u, w] & dw) if pick == 1 else ((odd_bits[u, w] ^ all1) & dw)
                    w_base = s_base + ((w - w0) << 6)
                    while pw:
                        lsb = pw & ((pw ^ all1) + np.uint64(1))
                        e_cnt[w_base + _pop64(lsb - np.uint64(1))] += 1
                        pw ^= lsb
    u_edge_off = np.empty(m + 1, np.int64)
    u_edge_off[0] = 0
    for u in range(m):
        u_edge_off[u + 1] = u_edge_off[u] + u_e_cnt[u]
    edge_off = np.empty(total_slots + 1, np.int64)
    edge_off[0] = 0
    for s in range(total_slots):
        edge_off[s + 1] = edge_off[s] + e_cnt[s]
    lm_off = np.empty(m + 1, np.int64)
    lm_off[0] = 0
    for u in range(m):
        lm_off[u + 1] = lm_off[u] + u_p_cnt[u]
    pm_off = np.empty(n_parents + 1, np.int64)
    pm_off[0] = 0
    for p in range(n_parents):
        pm_off[p + 1] = pm_off[p] + p_cnt[p]
    nnz_e = u_edge_off[m]
    nnz_p = lm_off[m]
    u_edge_slot = np.empty(nnz_e, np.int64)
    edge_loci = np.empty(nnz_e, np.int64)
    lm_p = np.empty(nnz_p, np.int64)
    lm_r = np.empty(nnz_p, np.int64)
    lm_t = np.empty(nnz_p, np.int64)
    pm_loci = np.empty(nnz_p, np.int64)
    pm_r = np.empty(nnz_p, np.int64)
    pm_t = np.empty(nnz_p, np.int64)
    e_cur = edge_off[:-1].copy()
    p_cur = pm_off[:-1].copy()
    for u in range(m):
        ue_pos = u_edge_off[u]
        lm_pos = lm_off[u]
        for p in range(n_parents):
            w0 = pw_off[p]
            w1 = pw_off[p + 1]
            n_p = np.int64(0)
            k_p = np.int64(0)
            first_odd = np.int64(-1)
            for w in range(w0, w1):
                dw = dec_bits[u, w]
                if dw:
                    if first_odd < 0:
                        lsb = dw & ((dw ^ all1) + np.uint64(1))
                        first_odd = np.int64(1) if (odd_bits[u, w] & lsb) != np.uint64(0) else np.int64(0)
                    n_p += _pop64(dw)
                    k_p += _pop64(odd_bits[u, w] & dw)
            if 0 < k_p < n_p:
                if 2 * k_p < n_p:
                    pick = np.int64(1)
                    a_p = k_p
                elif 2 * k_p > n_p:
                    pick = np.int64(0)
                    a_p = n_p - k_p
                else:
                    pick = first_odd
                    a_p = k_p
                r_p = parent_sizes[p] - (n_p - a_p)
                t_p = r_p + a_p
                lm_p[lm_pos] = p
                lm_r[lm_pos] = r_p
                lm_t[lm_pos] = t_p
                lm_pos += 1
                pp = p_cur[p]
                pm_loci[pp] = u
                pm_r[pp] = r_p
                pm_t[pp] = t_p
                p_cur[p] = pp + 1
                s_base = p_slot_off[p]
                for w in range(w0, w1):
                    dw = dec_bits[u, w]
                    if not dw:
                        continue
                    pw = (odd_bits[u, w] & dw) if pick == 1 else ((odd_bits[u, w] ^ all1) & dw)
                    w_base = s_base + ((w - w0) << 6)
                    while pw:
                        lsb = pw & ((pw ^ all1) + np.uint64(1))
                        slot = w_base + _pop64(lsb - np.uint64(1))
                        u_edge_slot[ue_pos] = slot
                        ue_pos += 1
                        ep = e_cur[slot]
                        edge_loci[ep] = u
                        e_cur[slot] = ep + 1
                        pw ^= lsb
    by_r_loci = np.empty(nnz_p, np.int64)
    by_r_val = np.empty(nnz_p, np.int64)
    by_t_loci = np.empty(nnz_p, np.int64)
    by_t_val = np.empty(nnz_p, np.int64)
    for p in range(n_parents):
        p0 = pm_off[p]
        p1 = pm_off[p + 1]
        cnt = p1 - p0
        if cnt == 0:
            continue
        if cnt == 1:
            by_r_loci[p0] = pm_loci[p0]
            by_r_val[p0] = pm_r[p0]
            by_t_loci[p0] = pm_loci[p0]
            by_t_val[p0] = pm_t[p0]
            continue
        # Both thresholds are integers in [0, parent_size]. Stable descending counting
        # passes preserve locus order within ties without sorting a chromosome per parent.
        size = parent_sizes[p]
        for values, loci_out, values_out in ((pm_r, by_r_loci, by_r_val), (pm_t, by_t_loci, by_t_val)):
            cursor = np.zeros(size + 1, np.int64)
            for k in range(p0, p1):
                cursor[values[k]] += 1
            cur = p0
            for value in range(size, -1, -1):
                count = cursor[value]
                cursor[value] = cur
                cur += count
            for k in range(p0, p1):
                value = values[k]
                slot = cursor[value]
                cursor[value] += 1
                loci_out[slot] = pm_loci[k]
                values_out[slot] = value
    return (
        u_edge_off,
        u_edge_slot,
        edge_off,
        edge_loci,
        lm_off,
        lm_p,
        lm_r,
        lm_t,
        pm_off,
        by_r_loci,
        by_r_val,
        by_t_loci,
        by_t_val,
    )


@kernel(overloads=_OVERLOADS["_pairing_scores_dense"], cache=True, nogil=True)
def _pairing_scores_dense(
    dec_bits, odd_bits, pw_off, sw_lp, sw_l1mp, dc_lp, dc_l1mp, cap, mask, shift, positive_only, disc_subset
):
    """Symmetric pairing log-LR matrix of every locus pair (for direct _pairing_log_lr callers)."""
    n_loci = dec_bits.shape[0]
    n_parents = len(pw_off) - 1
    scores = np.full((n_loci, n_loci), -np.inf)
    c_n = np.empty(n_parents, np.int64)
    c_h = np.empty(n_parents, np.int64)
    c_t = np.empty(n_parents, np.int64)
    c_d = np.empty(n_parents, np.int64)
    disc_sums = np.empty(dc_lp.shape[0], np.float64)
    sw_sums = np.empty(sw_lp.shape[0], np.float64)
    sw_keys = np.full(cap, -1, np.int64)
    sw_tbl = np.empty((cap, sw_lp.shape[0]), np.float64)
    dc_keys = np.full(cap, -1, np.int64)
    dc_tbl = np.empty((cap, dc_lp.shape[0]), np.float64)
    for first in range(n_loci):
        for second in range(first + 1, n_loci):
            sc = _score_pair_bits(
                dec_bits,
                odd_bits,
                pw_off,
                first,
                second,
                c_n,
                c_h,
                c_t,
                c_d,
                disc_sums,
                sw_sums,
                sw_keys,
                sw_tbl,
                dc_keys,
                dc_tbl,
                mask,
                shift,
                sw_lp,
                sw_l1mp,
                dc_lp,
                dc_l1mp,
                positive_only,
                disc_subset,
            )
            scores[first, second] = scores[second, first] = sc
    return scores


@kernel(overloads=_OVERLOADS["_canonicalize_and_bounds"], cache=True, nogil=True)
def _canonicalize_and_bounds(dec_bits, odd_bits, pw_off, log_odds_e_min):
    """Canonicalize per-parent odd bitstrings under 0/1 parity flips and compute exact algebraic
    upper bounds on ``pairing_log_lr(u, v)`` (D10-34).

    Proof: for any ``e in [e_min, 0.5]`` and ``0 <= m <= n - m``,
    ``L_mix(0, n; e) - L_mix(m, n; e) <= m * log((1 - e_min) / e_min)`` and
    ``L_mix(0, n; e) - L_mix(m, n; 0.5) <= (n - 1) * log(2)``. Dropping edges can only decrease
    both ``m`` and ``n - 1``, so ``pairing_log_lr(u, v) <= min(ub[u], ub[v])`` holds for all pairs.
    """
    m = dec_bits.shape[0]
    n_words = dec_bits.shape[1]
    n_parents = len(pw_off) - 1
    canon_odd = np.zeros((m, n_words), np.uint64)
    ub = np.zeros(m, np.float64)
    all1 = np.uint64(0xFFFFFFFFFFFFFFFF)
    for u in range(m):
        m_tot = np.int64(0)
        n_m1_tot = np.int64(0)
        for p in range(n_parents):
            w0 = pw_off[p]
            w1 = pw_off[p + 1]
            n_p = np.int64(0)
            k_p = np.int64(0)
            flip = False
            found_first = False
            for w in range(w0, w1):
                dw = dec_bits[u, w]
                if dw:
                    ow = odd_bits[u, w] & dw
                    if not found_first:
                        lsb = dw & ((dw ^ all1) + np.uint64(1))
                        flip = (ow & lsb) != np.uint64(0)
                        found_first = True
                    n_p += _pop64(dw)
                    k_p += _pop64(ow)
            if n_p >= 2:
                m_p = k_p if k_p <= n_p - k_p else n_p - k_p
                m_tot += m_p
                # One switch rate is fitted across parents. Even concordant parents
                # contribute to the comparison against a common rate of one half.
                n_m1_tot += n_p - 1
            for w in range(w0, w1):
                dw = dec_bits[u, w]
                if dw:
                    ow = odd_bits[u, w] & dw
                    canon_odd[u, w] = (ow ^ dw) if flip else ow
        ub_m = float(m_tot) * log_odds_e_min
        ub_n = float(n_m1_tot) * _LOG2
        ub[u] = ub_m if ub_m <= ub_n else ub_n
    return canon_odd, ub


@kernel(overloads=_OVERLOADS["_pairing_self_scores"], cache=True, nogil=True)
def _pairing_self_scores(dec_bits, odd_bits, pw_off, group_sizes, sw_lp, sw_l1mp, dc_lp, dc_l1mp, cap, mask, shift):
    """Exact self-pairing score of every duplicate canonical pattern (group_sizes[u] >= 2)."""
    m = dec_bits.shape[0]
    n_parents = len(pw_off) - 1
    out = np.zeros(m, np.float64)
    c_n = np.empty(n_parents, np.int64)
    c_h = np.empty(n_parents, np.int64)
    c_t = np.empty(n_parents, np.int64)
    c_d = np.empty(n_parents, np.int64)
    disc_sums = np.empty(dc_lp.shape[0], np.float64)
    sw_sums = np.empty(sw_lp.shape[0], np.float64)
    sw_keys = np.full(cap, -1, np.int64)
    sw_tbl = np.empty((cap, sw_lp.shape[0]), np.float64)
    dc_keys = np.full(cap, -1, np.int64)
    dc_tbl = np.empty((cap, dc_lp.shape[0]), np.float64)
    for u in range(m):
        if group_sizes[u] < 2:
            continue
        sc = _score_pair_bits(
            dec_bits,
            odd_bits,
            pw_off,
            u,
            u,
            c_n,
            c_h,
            c_t,
            c_d,
            disc_sums,
            sw_sums,
            sw_keys,
            sw_tbl,
            dc_keys,
            dc_tbl,
            mask,
            shift,
            sw_lp,
            sw_l1mp,
            dc_lp,
            dc_l1mp,
            True,
            True,
        )
        if sc > 0.0:
            out[u] = sc
    return out


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _update_best(best_u, best_sc, rep_idx, u, v, sc, rev):
    if sc <= 0.0:
        return
    bsu = best_sc[u]
    bu = best_u[u]
    rv = rep_idx[v]
    if sc > bsu or (sc == bsu and (bu < 0 or ((rev and rv > rep_idx[bu]) or (not rev and rv < rep_idx[bu])))):
        best_sc[u] = sc
        best_u[u] = v
    bsv = best_sc[v]
    bv = best_u[v]
    ru = rep_idx[u]
    if sc > bsv or (sc == bsv and (bv < 0 or ((rev and ru > rep_idx[bv]) or (not rev and ru < rep_idx[bv])))):
        best_sc[v] = sc
        best_u[v] = u


@kernel(overloads=_OVERLOADS["_pairing_best_sparse"], cache=True, nogil=True)
def _pairing_best_sparse(
    dec_bits,
    odd_bits,
    pw_off,
    parent_sizes,
    u_edge_off,
    u_edge_slot,
    edge_off,
    edge_loci,
    lm_off,
    lm_p,
    lm_r,
    lm_t,
    pm_off,
    by_r_loci,
    by_r_val,
    by_t_loci,
    by_t_val,
    rep_idx,
    ub,
    floor_sc,
    sw_lp,
    sw_l1mp,
    dc_lp,
    dc_l1mp,
    cap,
    mask,
    shift,
    rev,
):
    """Exact branch-and-bound online best positive pairing partner per unique pattern in O(U) RAM (D10-34)."""
    m = dec_bits.shape[0]
    n_parents = len(pw_off) - 1
    best_u = np.full(m, -1, np.int64)
    best_sc = np.zeros(m, np.float64)
    seen = np.zeros(m, np.int64)
    cands = np.empty(m, np.int64)
    c_n = np.empty(n_parents, np.int64)
    c_h = np.empty(n_parents, np.int64)
    c_t = np.empty(n_parents, np.int64)
    c_d = np.empty(n_parents, np.int64)
    disc_sums = np.empty(dc_lp.shape[0], np.float64)
    sw_sums = np.empty(sw_lp.shape[0], np.float64)
    sw_keys = np.full(cap, -1, np.int64)
    sw_tbl = np.empty((cap, sw_lp.shape[0]), np.float64)
    dc_keys = np.full(cap, -1, np.int64)
    dc_tbl = np.empty((cap, dc_lp.shape[0]), np.float64)
    for u in range(m):
        stamp = u + 1
        n_cand = 0
        for s_idx in range(u_edge_off[u], u_edge_off[u + 1]):
            slot = u_edge_slot[s_idx]
            for pos in range(edge_off[slot + 1] - 1, edge_off[slot] - 1, -1):
                v = edge_loci[pos]
                if v <= u:
                    break
                if seen[v] != stamp:
                    seen[v] = stamp
                    cands[n_cand] = v
                    n_cand += 1
        for mp in range(lm_off[u], lm_off[u + 1]):
            p = lm_p[mp]
            dp = parent_sizes[p]
            need_r = dp - lm_t[mp]
            need_t = dp - lm_r[mp]
            p0 = pm_off[p]
            p1 = pm_off[p + 1]
            for pos in range(p0, p1):
                if by_r_val[pos] <= need_r:
                    break
                v = by_r_loci[pos]
                if v > u and seen[v] != stamp:
                    seen[v] = stamp
                    cands[n_cand] = v
                    n_cand += 1
            for pos in range(p0, p1):
                if by_t_val[pos] <= need_t:
                    break
                v = by_t_loci[pos]
                if v > u and seen[v] != stamp:
                    seen[v] = stamp
                    cands[n_cand] = v
                    n_cand += 1
        cur_u = best_sc[u] if best_sc[u] >= floor_sc[u] else floor_sc[u]
        ub_u = ub[u]
        for ci in range(n_cand):
            v = cands[ci]
            ub_pair = ub[v] if ub[v] <= ub_u else ub_u
            cur_v = best_sc[v] if best_sc[v] >= floor_sc[v] else floor_sc[v]
            if cur_u > ub_pair + 1e-12 and cur_v > ub_pair + 1e-12:
                continue
            sc = _score_pair_bits(
                dec_bits,
                odd_bits,
                pw_off,
                u,
                v,
                c_n,
                c_h,
                c_t,
                c_d,
                disc_sums,
                sw_sums,
                sw_keys,
                sw_tbl,
                dc_keys,
                dc_tbl,
                mask,
                shift,
                sw_lp,
                sw_l1mp,
                dc_lp,
                dc_l1mp,
                True,
                True,
            )
            _update_best(best_u, best_sc, rep_idx, u, v, sc, rev)
            if best_sc[u] > cur_u:
                cur_u = best_sc[u]
    return best_u, best_sc


def _cache_shape(d_max: int, n_parents: int, n_loci: int) -> tuple[int, int, int]:
    """Return (cap, mask, shift) for the bounded direct-mapped (n, m) mixture cache."""
    if d_max < 2 or n_parents <= 0 or n_loci < 2:
        return 2, 1, 63
    max_cap = 1 << _PAIR_CACHE_MAX_BITS
    distinct = (d_max // 2 + 1) * (d_max - d_max // 2)
    max_pairs = min(max_cap, n_loci * (n_loci - 1) // 2)
    needed = min(distinct, max_pairs * max(1, n_parents) * 3)
    target = min(max_cap, max(2, needed * 2))
    bits = min(_PAIR_CACHE_MAX_BITS, max(1, (target - 1).bit_length()))
    cap = 1 << bits
    return cap, cap - 1, 64 - bits


def _pairing_log_lr(loci, parents, *, parent_offsets=None, parent_edges=None, positive_only: bool = False):
    """Pairing statistic of every locus pair."""
    n_loci = len(loci)
    if n_loci == 0:
        return np.empty((0, 0), dtype=np.float64)
    if n_loci == 1:
        return np.full((1, 1), -np.inf, dtype=np.float64)
    decidable = np.ascontiguousarray([locus["decidable"] for locus in loci], dtype=np.bool_)
    odd = np.ascontiguousarray([locus["odd"] for locus in loci], dtype=np.uint8)
    if parent_offsets is None:
        parent_edges = np.ascontiguousarray(np.argsort(parents, kind="stable"), dtype=np.int64)
        parent_offsets = np.ascontiguousarray(
            np.r_[0, np.cumsum(np.unique(parents, return_counts=True)[1])], dtype=np.int64
        )
    else:
        parent_offsets = np.ascontiguousarray(parent_offsets, dtype=np.int64)
        parent_edges = np.ascontiguousarray(parent_edges, dtype=np.int64)
    if len(parent_offsets) <= 1:
        return np.full((n_loci, n_loci), -np.inf, dtype=np.float64)
    p_sizes = np.diff(parent_offsets).astype(np.int64, copy=False)
    pw_off = np.empty(len(p_sizes) + 1, dtype=np.int64)
    pw_off[0] = 0
    np.cumsum((p_sizes + 63) // 64, out=pw_off[1:])
    dec_bits, odd_bits = _pack_parent_bits(decidable, odd, parent_offsets, parent_edges, pw_off)
    d_max = int(p_sizes.max()) if len(p_sizes) else 0
    cap, mask, shift = _cache_shape(d_max, len(p_sizes), n_loci)
    return _pairing_scores_dense(
        dec_bits,
        odd_bits,
        pw_off,
        _SWITCH_LOG_P_1D,
        _SWITCH_LOG_1MP_1D,
        _DISCORDANCE_LOG_P_1D,
        _DISCORDANCE_LOG_1MP_1D,
        cap,
        mask,
        shift,
        bool(positive_only),
        _DISC_SUBSET_OF_SWITCH,
    )


def _estimate_candidate_pairs(
    edge_off: NDArray[np.int64],
    lm_p: NDArray[np.int64],
    lm_r: NDArray[np.int64],
    lm_t: NDArray[np.int64],
    pm_off: NDArray[np.int64],
    by_r_loci: NDArray[np.int64],
    by_r_val: NDArray[np.int64],
    by_t_loci: NDArray[np.int64],
    by_t_val: NDArray[np.int64],
    parent_sizes: NDArray[np.int64],
    n_active: int,
    budget: int,
) -> int:
    """Upper bound on unique candidate locus pairs visited by _pairing_best_sparse (stops once > budget).

    Counts exact unique unordered pairs ``{u, v}`` (``u != v``) per parent for the ``r_v + t_u > d_p`` or
    ``r_u + t_v > d_p`` threshold filter (no self-pair or symmetric double-counting) via count buckets whenever
    the ordered-pair bounds bracket ``budget``.
    """
    deg = np.diff(edge_off)
    est_lb = int(np.sum(deg * (deg - 1) // 2))
    if est_lb > budget:
        return est_lb
    est_ub = est_lb
    n_parents = len(parent_sizes)
    if len(lm_p):
        self_by_p = np.bincount(lm_p[(lm_r + lm_t) > parent_sizes[lm_p]], minlength=n_parents)
    else:
        self_by_p = np.zeros(n_parents, dtype=np.int64)
    pending: list[tuple[int, int, int, int, int, NDArray[np.int64]]] = []
    for p in range(n_parents):
        p0 = int(pm_off[p])
        p1 = int(pm_off[p + 1])
        if p1 - p0 <= 1:
            continue
        dp = int(parent_sizes[p])
        rv = by_r_val[p0:p1]
        tv = by_t_val[p0:p1]
        if int(rv[0]) + int(tv[0]) <= dp:
            continue
        # r + t > d iff d - r < t. Rank via the bounded parent-size counts.
        ri_arr = np.r_[0, np.cumsum(np.bincount(dp - rv, minlength=dp + 1))][tv]
        dir_cnt = int(ri_arr.sum())
        if dir_cnt == 0:
            continue
        self_p = int(self_by_p[p])
        ub = dir_cnt - self_p
        lb = (ub + 1) // 2
        est_lb += lb
        est_ub += ub
        if est_lb > budget:
            return est_lb
        if ub > lb:
            pending.append((p0, p1, dp, dir_cnt, self_p, ri_arr))
    if est_ub <= budget or not pending:
        return est_ub
    t_of = np.empty(n_active, dtype=np.int64)
    r_of = np.empty(n_active, dtype=np.int64)
    for p0, p1, dp, dir_cnt, self_p, ri_arr in pending:
        cnt = p1 - p0
        rl = by_r_loci[p0:p1]
        rv = by_r_val[p0:p1]
        tl = by_t_loci[p0:p1]
        tv = by_t_val[p0:p1]
        t_of[tl] = tv
        r_of[rl] = rv
        # The reverse sweep only admits more rows. Count those also meeting the other
        # directional threshold in O(parent_size) per row. Parent sizes sum to edge count.
        admitted = [0] * (dp + 1)
        ri = 0
        both_dir = 0
        for q in range(cnt - 1, -1, -1):
            target_ri = int(ri_arr[q])
            while ri < target_ri:
                admitted[int(t_of[rl[ri]])] += 1
                ri += 1
            if ri:
                both_dir += sum(admitted[dp - int(r_of[tl[q]]) + 1:])
        exact_p = dir_cnt - (both_dir + self_p) // 2
        ub = dir_cnt - self_p
        lb = (ub + 1) // 2
        est_lb += exact_p - lb
        est_ub -= ub - exact_p
        if est_lb > budget:
            return est_lb
        if est_ub <= budget:
            return est_ub
    return est_ub


def _best_pairing_scores(
    decidable_all: NDArray[np.bool_],
    loci: Sequence[_Locus],
    parent_offsets: NDArray[np.int64],
    parent_edges: NDArray[np.int64],
    mixed_parents: Sequence[int] | NDArray[np.int64],
    *,
    reverse: bool = False,
    mixing_scores: Sequence[float] | NDArray[np.float64] | None = None,
    max_pairing_loci: int | None = None,
    search_status: np.ndarray | None = None,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Best positive-score pairing partner and score per locus in O(J) pairing RAM (D10-34).

    Deduplicates canonical 0/1-flip-invariant parity patterns and applies exact algebraic branch-and-bound
    pruning over the sparse minority/threshold inverted index with no hard 512-locus truncation cliff.
    Explicit integer ``max_pairing_loci`` remains honored when supplied by callers.
    """
    n_loci = len(loci)
    best_j = np.full(n_loci, -1, dtype=np.int64)
    best_score = np.zeros(n_loci, dtype=np.float64)
    if max_pairing_loci is not None:
        if isinstance(max_pairing_loci, (bool, np.bool_)) or max_pairing_loci < 0:
            raise ValueError(f"max_pairing_loci must be >= 0 or None, got {max_pairing_loci!r}")
        cap_loci: int | None = int(max_pairing_loci)
        if cap_loci < 2:
            return best_j, best_score
    else:
        cap_loci = None
    if n_loci < 2 or len(parent_offsets) <= 1:
        return best_j, best_score
    rev = bool(reverse)
    if not _DISC_SUBSET_OF_SWITCH:
        scores = _pairing_log_lr(
            loci, np.empty(0, dtype=np.int64), parent_offsets=parent_offsets, parent_edges=parent_edges, positive_only=True
        )
        for i in range(n_loci):
            j = conv_argmax(scores[i], reverse=rev)
            if j >= 0 and scores[i, j] > 0.0:
                best_j[i] = j
                best_score[i] = float(scores[i, j])
        return best_j, best_score
    active = np.flatnonzero(np.asarray(mixed_parents, dtype=np.int64) > 0).astype(np.int64, copy=False)
    if len(active) < 2:
        return best_j, best_score
    if search_status is not None:
        search_status[active] = "full"
    sizes_all = np.diff(parent_offsets)
    keep_p = np.flatnonzero(sizes_all >= 2)
    if len(keep_p) == 0:
        return best_j, best_score
    if len(keep_p) == len(sizes_all):
        p_off = np.ascontiguousarray(parent_offsets, dtype=np.int64)
        p_edges = np.ascontiguousarray(parent_edges, dtype=np.int64)
        p_sizes = np.ascontiguousarray(sizes_all, dtype=np.int64)
    else:
        p_sizes = np.ascontiguousarray(sizes_all[keep_p], dtype=np.int64)
        p_off = np.empty(len(keep_p) + 1, dtype=np.int64)
        p_off[0] = 0
        np.cumsum(p_sizes, out=p_off[1:])
        p_edges = np.ascontiguousarray(
            np.concatenate([parent_edges[parent_offsets[p] : parent_offsets[p + 1]] for p in keep_p]), dtype=np.int64
        )
    pw_off = np.empty(len(p_sizes) + 1, dtype=np.int64)
    pw_off[0] = 0
    np.cumsum((p_sizes + 63) // 64, out=pw_off[1:])
    dec_act = np.ascontiguousarray(decidable_all[active], dtype=np.bool_)
    odd_act = np.ascontiguousarray([loci[int(i)]["odd"] for i in active], dtype=np.uint8)
    dec_bits, odd_bits = _pack_parent_bits(dec_act, odd_act, p_off, p_edges, pw_off)
    if cap_loci is not None and len(active) > cap_loci:
        idx_raw = _build_pairing_index(dec_bits, odd_bits, pw_off, p_sizes)
        budget = cap_loci * (cap_loci - 1) // 2
        if _estimate_candidate_pairs(
            idx_raw[2],
            idx_raw[5],
            idx_raw[6],
            idx_raw[7],
            idx_raw[8],
            idx_raw[9],
            idx_raw[10],
            idx_raw[11],
            idx_raw[12],
            p_sizes,
            len(active),
            budget,
        ) > budget:
            mix = (
                np.asarray(mixing_scores, dtype=np.float64)[active]
                if mixing_scores is not None
                else np.zeros(len(active), dtype=np.float64)
            )
            # Linear selection preserving the report's first/last tie convention at the boundary.
            threshold = np.partition(mix, len(mix) - cap_loci)[len(mix) - cap_loci]
            keep = mix > threshold
            need = cap_loci - int(keep.sum())
            ties = np.flatnonzero(mix == threshold)
            keep[ties[-need:] if rev else ties[:need]] = True
            keep_u = np.flatnonzero(keep)
            if search_status is not None:
                search_status[active] = "omitted"
                search_status[active[keep_u]] = "capped"
            active = active[keep_u]
            dec_bits = np.ascontiguousarray(dec_bits[keep_u], dtype=np.uint64)
            odd_bits = np.ascontiguousarray(odd_bits[keep_u], dtype=np.uint64)
    e_min = float(DISCORDANCE_GRID[0])
    log_odds_e_min = math.log((1.0 - e_min) / e_min)
    canon_odd, ub_all = _canonicalize_and_bounds(dec_bits, odd_bits, pw_off, log_odds_e_min)
    # Deduplicate identical canonical (dec_bits, canon_odd) patterns so duplicate clusters resolve in O(1).
    groups_map: dict[bytes, int] = {}
    group_members: list[list[int]] = []
    group_first_idx: list[int] = []
    for loc_u in range(len(active)):
        sig = dec_bits[loc_u].tobytes() + canon_odd[loc_u].tobytes()
        gid = groups_map.get(sig)
        if gid is None:
            gid = len(group_members)
            groups_map[sig] = gid
            group_members.append([loc_u])
            group_first_idx.append(loc_u)
        else:
            group_members[gid].append(loc_u)
    n_uniq = len(group_members)
    first_arr = np.asarray(group_first_idx, dtype=np.int64)
    ub_uniq = ub_all[first_arr]
    # Order unique patterns descending by exact upper bound for maximal branch-and-bound pruning.
    order_u = np.argsort(-ub_uniq, kind="stable")
    u_src = first_arr[order_u]
    u_dec = np.ascontiguousarray(dec_bits[u_src], dtype=np.uint64)
    u_odd = np.ascontiguousarray(canon_odd[u_src], dtype=np.uint64)
    u_ub = np.ascontiguousarray(ub_uniq[order_u], dtype=np.float64)
    u_members = [group_members[int(g)] for g in order_u]
    u_sizes = np.asarray([len(m_list) for m_list in u_members], dtype=np.int64)
    # Canonical active-locus representative for external ties: last locus under rev else first locus.
    rep_idx = np.asarray([m_list[-1] if rev else m_list[0] for m_list in u_members], dtype=np.int64)
    cap, mask, shift = _cache_shape(int(p_sizes.max()), len(p_sizes), max(2, n_uniq))
    self_sc = _pairing_self_scores(
        u_dec,
        u_odd,
        pw_off,
        u_sizes,
        _SWITCH_LOG_P_1D,
        _SWITCH_LOG_1MP_1D,
        _DISCORDANCE_LOG_P_1D,
        _DISCORDANCE_LOG_1MP_1D,
        cap,
        mask,
        shift,
    )
    if n_uniq >= 2:
        idx_u = _build_pairing_index(u_dec, u_odd, pw_off, p_sizes)
        ext_u, ext_sc = _pairing_best_sparse(
            u_dec,
            u_odd,
            pw_off,
            p_sizes,
            *idx_u,
            rep_idx,
            u_ub,
            self_sc,
            _SWITCH_LOG_P_1D,
            _SWITCH_LOG_1MP_1D,
            _DISCORDANCE_LOG_P_1D,
            _DISCORDANCE_LOG_1MP_1D,
            cap,
            mask,
            shift,
            rev,
        )
    else:
        ext_u = np.full(n_uniq, -1, dtype=np.int64)
        ext_sc = np.zeros(n_uniq, dtype=np.float64)
    # Expand unique-pattern winners back to individual active loci with exact rev tie-breaking.
    for u in range(n_uniq):
        m_list = u_members[u]
        s_sc = float(self_sc[u])
        e_u = int(ext_u[u])
        e_sc = float(ext_sc[u]) if e_u >= 0 else 0.0
        e_partner = int(rep_idx[e_u]) if e_u >= 0 else -1
        has_self = len(m_list) >= 2 and s_sc > 0.0
        if not has_self and e_sc <= 0.0:
            continue
        for loc_u in m_list:
            win_p = e_partner if e_sc > 0.0 else -1
            win_sc = e_sc if e_sc > 0.0 else 0.0
            if has_self:
                if rev:
                    s_partner = m_list[-2] if loc_u == m_list[-1] else m_list[-1]
                else:
                    s_partner = m_list[1] if loc_u == m_list[0] else m_list[0]
                if s_sc > win_sc or (
                    s_sc == win_sc
                    and (win_p < 0 or (s_partner > win_p if rev else s_partner < win_p))
                ):
                    win_p = s_partner
                    win_sc = s_sc
            if win_p >= 0 and win_sc > 0.0:
                best_j[active[loc_u]] = active[win_p]
                best_score[active[loc_u]] = win_sc
    return best_j, best_score


def _nearest_breakpoints(
    loci: Sequence[_Locus], bp_intervals: Sequence[tuple[int, int]], rev: bool
) -> list[tuple[str, float]]:
    """Nearest supplied breakpoint interval per locus in O((J + N_bp) log N_bp) with exact tie-breaking."""
    n_loci = len(loci)
    if not bp_intervals or n_loci == 0:
        return [("", float("nan"))] * n_loci
    items = [(int(s), int(e), -k if rev else k, f"{s}-{e}") for k, (s, e) in enumerate(bp_intervals)]
    ordered = (
        all(it[0] <= it[1] for it in items)
        and all(loci[i]["left"] <= loci[i]["right"] for i in range(n_loci))
        and all(loci[i]["right"] < loci[i + 1]["left"] for i in range(n_loci - 1))
    )
    if not ordered:
        out: list[tuple[str, float]] = []
        for locus in loci:
            nearest, distance = "", float("nan")
            left, right = locus["left"], locus["right"]
            for start, end, _, label in items:
                gap = float(max(start - right, left - end, 0))
                if (not gap > distance) if rev else (not gap >= distance):
                    nearest, distance = label, gap
            out.append((nearest, distance))
        return out
    by_start = sorted(items, key=lambda it: (it[0], it[2]))
    by_end = sorted(items, key=lambda it: (it[1], it[2]))
    m = len(items)
    s_ptr = 0
    e_ptr = 0
    heap: list[tuple[int, int, str]] = []
    best_left_e: int | None = None
    best_left_key = 0
    best_left_label = ""
    out = []
    for locus in loci:
        left = int(locus["left"])
        right = int(locus["right"])
        while s_ptr < m and by_start[s_ptr][0] <= right:
            _, e_val, key_val, label = by_start[s_ptr]
            heapq.heappush(heap, (key_val, e_val, label))
            s_ptr += 1
        while heap and heap[0][1] < left:
            heapq.heappop(heap)
        while e_ptr < m and by_end[e_ptr][1] < left:
            _, e_val, key_val, label = by_end[e_ptr]
            if best_left_e is None or e_val > best_left_e or (e_val == best_left_e and key_val < best_left_key):
                best_left_e, best_left_key, best_left_label = e_val, key_val, label
            e_ptr += 1
        if heap:
            out.append((heap[0][2], 0.0))
        elif best_left_e is not None and s_ptr < m:
            gap_l = left - best_left_e
            s_val, _, r_key, r_label = by_start[s_ptr]
            gap_r = s_val - right
            if gap_l < gap_r or (gap_l == gap_r and best_left_key < r_key):
                out.append((best_left_label, float(gap_l)))
            else:
                out.append((r_label, float(gap_r)))
        elif best_left_e is not None:
            out.append((best_left_label, float(left - best_left_e)))
        else:
            s_val, _, _, r_label = by_start[s_ptr]
            out.append((r_label, float(s_val - right)))
    return out


def _hotspot_ceiling(left, right, config, chromosome_map):
    """Point hotspot XOR background parity across the locus (Haldane)."""
    morgans = (
        float(np.diff(chromosome_map.cumulative_morgans(np.asarray([left, right], dtype=float)))[0])
        if chromosome_map.has_map
        else chromosome_map.fallback_rate_per_bp * (right - left)
    )
    background = haldane_fraction(max(morgans, 0.0))
    point = config.hotspot_switch_probability
    return point + background - 2.0 * point * background


def _eval_mixture_scalar(m_rows: list[tuple[int, int]], const: float, p: float) -> float:
    lp = math.log(p)
    l1mp = math.log1p(-p)
    total = const
    for m, nk in m_rows:
        a = m * lp + nk * l1mp
        b = nk * lp + m * l1mp
        if a >= b:
            total += a + math.log1p(math.exp(b - a)) - _LOG2
        else:
            total += b + math.log1p(math.exp(a - b)) - _LOG2
    return total


def _golden_max_scalar(
    m_rows: list[tuple[int, int]], const: float, lo: float, hi: float, val_lo: float, val_hi: float, reverse: bool
) -> tuple[float, float]:
    best_p = lo
    best_val = val_lo
    if (val_hi >= best_val) if reverse else (val_hi > best_val):
        best_p, best_val = hi, val_hi
    if hi <= lo:
        return best_p, best_val
    a, b = lo, hi
    span = b - a
    c = b - _INV_PHI * span
    d = a + _INV_PHI * span
    fc = _eval_mixture_scalar(m_rows, const, c)
    fd = _eval_mixture_scalar(m_rows, const, d)
    for _ in range(_GOLDEN_ITERS):
        if (fc > fd) if reverse else (fc >= fd):
            b, d, fd = d, c, fc
            c = b - _INV_PHI * (b - a)
            fc = _eval_mixture_scalar(m_rows, const, c)
        else:
            a, c, fc = c, d, fd
            d = a + _INV_PHI * (b - a)
            fd = _eval_mixture_scalar(m_rows, const, d)
    for cand_p, cand_val in ((c, fc), (d, fd), (0.5 * (a + b), _eval_mixture_scalar(m_rows, const, 0.5 * (a + b)))):
        if (cand_val > best_val) or (reverse and cand_val == best_val and cand_p > best_p):
            best_p, best_val = cand_p, cand_val
    return best_p, best_val


def _continuous_mixture_max(
    counts: NDArray[np.int64],
    p_min: float,
    p_max: float,
    grid: NDArray[np.float64],
    grid_vals: NDArray[np.float64],
    *,
    reverse: bool = False,
) -> tuple[float, float]:
    """Continuously maximize the 1D flip-mixture log-likelihood on [p_min, p_max] (D10-35)."""
    m_rows: list[tuple[int, int]] = []
    const = 0.0
    for row in counts:
        k, n = int(row[0]), int(row[1])
        if n >= 2:
            m = min(k, n - k)
            m_rows.append((m, n - m))
        elif n == 1:
            const -= _LOG2
    val_lo = _eval_mixture_scalar(m_rows, const, p_min)
    if p_max <= p_min:
        return p_min, val_lo
    val_hi = _eval_mixture_scalar(m_rows, const, p_max)
    best_p, best_val = p_min, val_lo
    if (val_hi >= best_val) if reverse else (val_hi > best_val):
        best_p, best_val = p_max, val_hi
    in_range = np.flatnonzero((grid >= p_min) & (grid <= p_max))
    if in_range.size == 0:
        cand_p, cand_val = _golden_max_scalar(m_rows, const, p_min, p_max, val_lo, val_hi, reverse)
        if (cand_val > best_val) or (reverse and cand_val == best_val and cand_p > best_p):
            best_p, best_val = cand_p, cand_val
        return best_p, best_val
    g0, g1 = int(in_range[0]), int(in_range[-1])
    brackets: list[tuple[float, float, float, float]] = []
    if float(grid[g0]) > p_min:
        brackets.append((p_min, float(grid[g0]), val_lo, float(grid_vals[g0])))
    if float(grid[g1]) < p_max:
        brackets.append((float(grid[g1]), p_max, float(grid_vals[g1]), val_hi))
    for g in range(g0, g1 + 1):
        sg = float(grid_vals[g])
        if (g > g0 and sg < float(grid_vals[g - 1])) or (g < g1 and sg < float(grid_vals[g + 1])):
            continue
        if (sg > best_val) or (reverse and sg == best_val and float(grid[g]) > best_p):
            best_p, best_val = float(grid[g]), sg
        a = float(grid[g - 1]) if g > g0 else p_min
        va = float(grid_vals[g - 1]) if g > g0 else val_lo
        b = float(grid[g + 1]) if g < g1 else p_max
        vb = float(grid_vals[g + 1]) if g < g1 else val_hi
        brackets.append((a, b, va, vb))
    for a, b, va, vb in brackets:
        cand_p, cand_val = _golden_max_scalar(m_rows, const, a, b, va, vb, reverse)
        if (cand_val > best_val) or (reverse and cand_val == best_val and cand_p > best_p):
            best_p, best_val = cand_p, cand_val
    return best_p, best_val


def _cluster_reported_intervals(
    reported: NDArray[np.int64],
    edge_of: NDArray[np.int64],
    *,
    reverse: bool = False,
) -> list[tuple[int, int, list[tuple[int, int]]]]:
    """Mirror-symmetric triangular-kernel mode clustering of reported crossover intervals (D10-33).

    Evaluates the continuous overlap kernel ``K(x) = sum_i max(0, 1 - |x - c_i| / h_i)`` over the
    sorted event coordinates ``{a_i, c_i, b_i}`` (symmetrized left+right for exact mirror invariance),
    floods saddles from highest to lowest, merging neighbouring components
    only where the intervening valley reaches half the lower component peak.
    A call follows the basin of its centre to the corresponding mode.
    """
    n_calls = len(reported)
    if n_calls == 0:
        return []
    lo_arr = np.asarray(reported[:, 0], dtype=np.int64)
    hi_arr = np.asarray(reported[:, 1], dtype=np.int64)
    c_arr = 0.5 * (lo_arr.astype(np.float64) + hi_arr.astype(np.float64))
    h_arr = np.maximum(0.5, 0.5 * (hi_arr - lo_arr).astype(np.float64))
    a_arr = c_arr - h_arr
    b_arr = c_arr + h_arr
    s_arr = 1.0 / h_arr

    ev_x = np.concatenate((a_arr, c_arr, b_arr))
    ev_ds = np.concatenate((s_arr, -2.0 * s_arr, s_arr))
    xs, inv = np.unique(ev_x, return_inverse=True)
    m = len(xs)
    ds = np.zeros(m, dtype=np.float64)
    np.add.at(ds, inv, ev_ds)

    # A zero-coverage gap has exactly zero slope and density. Reset the
    # integration there so a 1e-16 residual cannot grow over megabases
    # and alter a remote saddle tie. Use compensated sums within islands.
    delta = np.zeros(m, dtype=np.int64)
    np.add.at(delta, inv[:n_calls], 1)
    np.add.at(delta, inv[2 * n_calls:], -1)
    opened = np.cumsum(delta)
    k_vals = np.zeros(m, dtype=np.float64)
    for direction in (1, -1):
        slope = height = err = 0.0
        for i in (range(m - 1) if direction > 0 else range(m - 1, 0, -1)):
            j = i + direction
            if opened[min(i, j)] == 0:
                slope = height = err = 0.0
                continue
            change = ds[i] - err
            updated = slope + change
            err = (updated - slope) - change
            slope = updated
            height += slope * abs(xs[j] - xs[i])
            k_vals[j] += 0.5 * height
    np.maximum(k_vals, 0.0, out=k_vals)

    k_scale = max(1.0, float(k_vals.max())) if m else 1.0
    tol = 1e-11 * k_scale

    # Extract maximal local-maximum plateaus of K(x).
    peaks: list[tuple[int, int, float, float]] = []
    idx = 0
    while idx < m:
        v = float(k_vals[idx])
        if v <= tol:
            idx += 1
            continue
        end = idx
        while end + 1 < m and abs(float(k_vals[end + 1]) - v) <= tol:
            end += 1
        left_ok = idx == 0 or float(k_vals[idx - 1]) < v - tol
        right_ok = end == m - 1 or float(k_vals[end + 1]) < v - tol
        if left_ok and right_ok:
            x_pk = 0.5 * (float(xs[idx]) + float(xs[end]))
            h_pk = 0.5 * (float(k_vals[idx]) + float(k_vals[end]))
            peaks.append((idx, end, x_pk, h_pk))
        idx = end + 1

    if not peaks:
        peaks.append((0, m - 1, float(0.5 * (xs[0] + xs[-1])), 1.0))
    # The minimum between successive peaks is a watershed. A centre
    # on a slope belongs to its uphill mode, even if the nearest mode
    # in bp is across a gap. Split a flat minimum at its midpoint.
    saddles = []
    cuts = []
    for i in range(1, len(peaks)):
        start, stop = peaks[i - 1][1], peaks[i][0] + 1
        heights = k_vals[start:stop]
        valley = float(heights.min())
        low = np.flatnonzero(heights <= valley + tol) + start
        cuts.append(0.5 * (float(xs[low[0]]) + float(xs[low[-1]])))
        saddles.append(valley)

    # Highest saddle first. A low bridge may join a tall neighbour but
    # cannot then stand in for the taller peak at the next saddle.
    parent = list(range(len(peaks)))
    height = [peak[3] for peak in peaks]

    def root(index):
        while index != parent[index]:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    priority = sorted(range(len(saddles)), key=lambda i: -saddles[i])
    first = 0
    while first < len(priority):
        stop = first + 1
        while stop < len(priority) and saddles[priority[first]] - saddles[priority[stop]] <= tol:
            stop += 1
        for i in sorted(priority[first:stop], reverse=reverse):
            left, right = root(i), root(i + 1)
            valley = saddles[i]
            if valley > tol and valley >= 0.5 * min(height[left], height[right]) - tol:
                if height[right] > height[left]:
                    left, right = right, left
                parent[right] = left
        first = stop

    buckets: list[list[tuple[int, int]]] = [[] for _ in peaks]
    order = coordinate_order(reported[:, 1])
    order = order[coordinate_order(reported[order, 0])]
    for raw in order:
        i = int(raw)
        centre = float(c_arr[i])
        best = bisect_left(cuts, centre)
        if best < len(cuts) and cuts[best] == centre:
            delta = peaks[best + 1][3] - peaks[best][3]
            best += int(reverse if abs(delta) <= tol else delta > 0.0)
        buckets[root(best)].append((int(edge_of[i]), i))

    # When a wide supporting interval belongs to a different peak, a bucket
    # may have a gap even though the full density did not. Never XOR calls
    # across such a gap. Members are already in increasing start order.
    groups: list[tuple[int, int, list[tuple[int, int]]]] = []
    for bucket in buckets:
        members: list[tuple[int, int]] = []
        left_bp = right_bp = 0
        for edge, i in bucket:
            lo, hi = int(lo_arr[i]), int(hi_arr[i])
            if members and lo > right_bp:
                groups.append((left_bp, right_bp, members))
                members = []
            if not members:
                left_bp, right_bp = lo, hi
            right_bp = max(right_bp, hi)
            members.append((edge, i))
        if members:
            groups.append((left_bp, right_bp, members))
    groups.sort(key=lambda group: (group[0], group[1]))
    return groups


def _bonferroni_effective_pairs(
    callable_spans: NDArray[np.float64],
    reported: NDArray[np.int64],
    chromosome_map: ChromosomeGeneticMap,
) -> float:
    """Fixed chromosome-extent pairing multiplicity decoupled from locus count J (D10-33).

    Computes the continuous pair count ``0.5 * m_eff * (m_eff - 1)`` from the chromosome's callable
    genetic span at fixed grid resolution ``_BONFERRONI_GRID_MORGANS`` (floored at ``m_eff >= 2.0``),
    as a lower limit on the multiplicity penalty. The caller also covers every actual
    locus pair, including on short chromosomes and maps with plateaus.
    """
    span_lo = math.inf
    span_hi = -math.inf
    if len(callable_spans):
        s_arr = np.asarray(callable_spans, dtype=np.float64).reshape(-1, 3)
        valid = np.isfinite(s_arr[:, 0]) & np.isfinite(s_arr[:, 1]) & (s_arr[:, 1] >= s_arr[:, 0])
        if np.any(valid):
            span_lo = float(s_arr[valid, 0].min())
            span_hi = float(s_arr[valid, 1].max())
    if not (math.isfinite(span_lo) and math.isfinite(span_hi)) and len(reported):
        span_lo = float(reported[:, 0].min())
        span_hi = float(reported[:, 1].max())
    if not (math.isfinite(span_lo) and math.isfinite(span_hi)) or span_hi <= span_lo:
        return 1.0
    if chromosome_map.has_map:
        m_ends = np.asarray(chromosome_map.cumulative_morgans(np.asarray([span_lo, span_hi], dtype=float)), dtype=float)
        span_morgans = max(0.0, float(m_ends[1] - m_ends[0]))
    else:
        span_morgans = max(0.0, float(chromosome_map.fallback_rate_per_bp) * (span_hi - span_lo))
    m_eff = max(2.0, span_morgans / _BONFERRONI_GRID_MORGANS)
    return 0.5 * m_eff * (m_eff - 1.0)


def _exclude_uncertain_overlaps(decidable, admitted, reported, offsets, firsts, lasts):
    """Parity across the decoded span needs every possible switch on an edge.

    A call placed at another peak (including a rejected peak) may lie in this
    span. It is not evidence for absence of a switch. Count all such intervals
    by endpoint ranks, subtracting calls already included in each parity.
    Per-edge scratch is O(loci + calls on that edge).
    """
    memberships = [[] for _ in range(decidable.shape[1])]
    for j, item in enumerate(admitted):
        for edge, index in item[4]:
            memberships[edge].append((j, index))
    for edge, own in enumerate(memberships):
        calls = reported[offsets[edge]:offsets[edge + 1]]
        if not len(calls):
            continue
        overlaps = np.searchsorted(np.sort(calls[:, 0]), lasts, side="right")
        overlaps -= np.searchsorted(np.sort(calls[:, 1]), firsts, side="left")
        for j, index in own:
            if reported[index, 0] <= lasts[j] and reported[index, 1] >= firsts[j]:
                overlaps[j] -= 1
        decidable[:, edge] &= overlaps == 0


def detect_junctions(
    contig: str,
    names: Sequence[str],
    parents: np.ndarray,
    children: np.ndarray,
    crossovers: np.ndarray,
    crossover_offsets: np.ndarray,
    reported: np.ndarray,
    callable_spans: np.ndarray,
    callable_offsets: np.ndarray,
    config: JunctionParameters,
    chromosome_map: ChromosomeGeneticMap,
    breakpoints: tuple[NDArray[np.int64], NDArray[np.int64], tuple[str, ...]] | None = None,
    *,
    reverse: bool = False,
) -> tuple[JunctionLocus, ...]:
    """Junction loci of one chromosome (module docstring); per-edge tables are packed with offsets. Exact ties of
    the report go to the last candidate under the convention reversal (module docstring)."""
    rev = bool(reverse)
    edges = len(parents)
    edge_of = np.repeat(np.arange(edges), np.diff(crossover_offsets))
    groups = _cluster_reported_intervals(reported, edge_of, reverse=rev)
    admitted: list[tuple[int, int, float, float, list[tuple[int, int]], int, NDArray[np.uint8]]] = []
    for left, right, members in groups:
        parent_count = len({int(parents[edge]) for edge, _ in members})
        if parent_count < config.minimum_parents:
            continue
        decoded = np.asarray([crossovers[index, :2] for _, index in members])
        first, last = (
            float(cast(Callable[[], np.float64], decoded[:, 0].min)()),
            float(cast(Callable[[], np.float64], decoded[:, 1].max)()),
        )
        odd = np.zeros(edges, dtype=np.uint8)
        for edge, _ in members:
            odd[edge] ^= 1
        admitted.append((left, right, first, last, members, parent_count, odd))
    # A local crossover only determines parity across its own endpoints.
    if admitted:
        firsts_arr = np.asarray([item[2] for item in admitted], dtype=np.float64)
        lasts_arr = np.asarray([item[3] for item in admitted], dtype=np.float64)
        spans_arr = np.asarray(callable_spans, dtype=np.float64).reshape(-1, 3)
        decidable_all = _decidable_matrix(
            _ro(firsts_arr, np.float64),
            _ro(lasts_arr, np.float64),
            _ro(spans_arr, np.float64),
            _ro(callable_offsets, np.int64),
        )
        if len(groups) > 1:
            _exclude_uncertain_overlaps(
                decidable_all, admitted, reported, crossover_offsets, firsts_arr, lasts_arr
            )
    else:
        decidable_all = np.zeros((0, edges), dtype=np.bool_)
    loci: list[_Locus] = [
        dict(
            left=left,
            right=right,
            first=first,
            last=last,
            members=members,
            parent_count=parent_count,
            odd=odd,
            decidable=decidable_all[j],
        )
        for j, (left, right, first, last, members, parent_count, odd) in enumerate(admitted)
    ]
    rows: list[dict[str, Any]] = []
    # Integer counts per parent need one pass over edges per locus. Stable CSR
    # preserves the parent and child report order and the likelihood sum order.
    unique_parents, parent_index, parent_sizes = np.unique(parents, return_inverse=True, return_counts=True)
    parent_edges = np.argsort(parents, kind="stable")
    parent_offsets = np.r_[0, np.cumsum(parent_sizes)].astype(np.int64)
    bp_intervals = breakpoint_intervals(breakpoints) if breakpoints is not None else ()
    nearest_bp = _nearest_breakpoints(loci, bp_intervals, rev)
    for number, locus in enumerate(loci):
        counts: list[tuple[int, int]] | NDArray[np.int64]
        children_text: list[str]
        counts, parent_text, children_text = [], [], []
        mixed = all_or_none = 0
        odd_decidable = locus["decidable"] & (locus["odd"] == 1)
        n_by_parent = np.bincount(parent_index[locus["decidable"]], minlength=len(unique_parents))
        k_by_parent = np.bincount(parent_index[odd_decidable], minlength=len(unique_parents))
        for index in np.flatnonzero(n_by_parent):
            parent = unique_parents[index]
            k, n = int(k_by_parent[index]), int(n_by_parent[index])
            counts.append((k, n))
            if k:
                parent_text.append(f"{names[parent]}:{k}/{n}")
                edges_here = parent_edges[parent_offsets[index] : parent_offsets[index + 1]]
                children_text.extend(names[child] for child in children[edges_here[odd_decidable[edges_here]]])
                mixed += k < n
                whole = k == n and n >= 2
                all_or_none += whole
        counts = np.asarray(counts, dtype=np.int64).reshape(-1, 2)
        odd_total = int(counts[:, 0].sum())
        decidable_total = int(counts[:, 1].sum())
        ceiling = _hotspot_ceiling(locus["left"], locus["right"], config, chromosome_map)
        if decidable_total == 0:
            switch_fraction = float("nan")
            flip_adjusted = float("nan")
            mixing_log_lr = 0.0
        elif not np.any(counts[:, 1] >= 2):
            # Every decidable parent has n = 1, where 1/2 p + 1/2 (1-p) == 1/2 identically: q is unidentifiable.
            switch_fraction = float(odd_total / decidable_total)
            flip_adjusted = float("nan")
            mixing_log_lr = 0.0
        else:
            p_min = float(SWITCH_GRID[0])
            p_max = float(SWITCH_GRID[-1])
            mixture = mixture_terms(counts, SWITCH_GRID).sum(axis=1)
            flip_adjusted, max_ll = _continuous_mixture_max(
                counts, p_min, p_max, SWITCH_GRID, mixture, reverse=rev
            )
            p_cap = min(max(ceiling, p_min), p_max)
            if flip_adjusted <= p_cap:
                bounded_max = max_ll
            else:
                _, bounded_max = _continuous_mixture_max(
                    counts, p_min, p_cap, SWITCH_GRID, mixture, reverse=rev
                )
            switch_fraction = float(odd_total / decidable_total)
            mixing_log_lr = max(float(max_ll - bounded_max), 0.0)
        nearest, distance = nearest_bp[number]
        rows.append(
            dict(
                contig=contig,
                locus=f"{contig}:{number}",
                left_bp=int(locus["left"]),
                right_bp=int(locus["right"]),
                calls_left_bp=math.floor(locus["first"]),
                calls_right_bp=math.ceil(locus["last"]),
                calls=len(locus["members"]),
                parents_with_calls=locus["parent_count"],
                odd_meioses=odd_total,
                decidable_meioses=decidable_total,
                switch_fraction=switch_fraction,
                flip_adjusted_switch_fraction=flip_adjusted,
                hotspot_ceiling=ceiling,
                mixed_parents=mixed,
                all_or_none_parents=all_or_none,
                parents=tuple(parent_text),
                children=tuple(children_text),
                mixing_log_lr=mixing_log_lr,
                paired_locus="",
                paired_odd_meioses=0,
                pairing_log_lr=0.0,
                pairing_tests=0,
                nearest_supplied_breakpoint=nearest,
                breakpoint_distance_bp=float(distance),
            )
        )
    eff_pairs = (
        _bonferroni_effective_pairs(callable_spans, reported, chromosome_map) if len(loci) > 1 else 0.0
    )
    # Report the size of the tested family. A fixed spatial reference can
    # stabilize the penalty but cannot justify discounting actual comparisons.
    tests = len(loci) * (len(loci) - 1) // 2
    bonferroni_penalty = math.log(max(eff_pairs, tests)) if tests else 0.0
    search_status = np.full(len(loci), "inactive", dtype="U8")
    best_j, best_score = (
        _best_pairing_scores(
            decidable_all,
            loci,
            parent_offsets,
            parent_edges,
            [row["mixed_parents"] for row in rows],
            reverse=rev,
            mixing_scores=[row["mixing_log_lr"] for row in rows],
            search_status=search_status,
        )
        if len(loci) > 1
        else (None, None)
    )
    for i, locus in enumerate(loci):
        # The best pairing is the first locus with the largest positive score (the last under the reversal).
        # Gate above floating-point summation drift so exact mathematical zeros never emit false pairings.
        j = -1 if best_j is None else int(best_j[i])
        score_ij = 0.0 if best_score is None else float(best_score[i])
        if j >= 0 and score_ij > 1e-12:
            other = loci[j]
            both = locus["decidable"] & other["decidable"]
            rows[i].update(
                paired_locus=rows[j]["locus"],
                paired_odd_meioses=int(((locus["odd"] == 1) & (other["odd"] == 1) & both).sum()),
                pairing_log_lr=score_ij,
            )
        rows[i]["pairing_tests"] = tests
        rows[i]["pairing_search"] = str(search_status[i])
    result = []
    min_switch = float(SWITCH_GRID[0])
    for row in rows:
        adjusted = row["pairing_log_lr"] - bonferroni_penalty
        row["junction_log_lr"] = max(row["mixing_log_lr"], adjusted, 0.0)
        row["flagged"] = bool(row["junction_log_lr"] >= config.flag_log_likelihood_ratio)
        if row["flagged"]:
            row["interpretation"] = "junction"
        elif row["all_or_none_parents"] and row["flip_adjusted_switch_fraction"] <= max(
            row["hotspot_ceiling"], min_switch
        ):
            row["interpretation"] = "parent_frame_flips"
        else:
            row["interpretation"] = "recombination_or_unresolved"
        result.append(JunctionLocus(**row))
    value = tuple(result)
    return value


def contig_breakpoints(
    rows: Sequence[tuple[str, int, int, str]], contig: str
) -> tuple[NDArray[np.int64], NDArray[np.int64], tuple[str, ...]] | None:
    """Ordinary intervals int64[K,2], reversed segments int64[J,2], all reasons.

    Returns None when the contig has no rows. Each array keeps its input order;
    the reason tuple interleaves both kinds in the original row order.
    """
    selected = [row for row in rows if row[0] == contig]
    if not selected:
        return None
    order = [(start, end) for _, start, end, reason in selected if not reason.startswith(REVERSED_SEGMENT)]
    reversed_segments = [(start, end) for _, start, end, reason in selected if reason.startswith(REVERSED_SEGMENT)]
    ordinary = np.asarray(order, dtype=np.int64).reshape(-1, 2)
    inverted = np.asarray(reversed_segments, dtype=np.int64).reshape(-1, 2)
    ordinary.flags.writeable = inverted.flags.writeable = False
    return ordinary, inverted, tuple(reason for *_, reason in selected)
