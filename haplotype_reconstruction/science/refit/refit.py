"""Conditional founder-allele refit kernel.

Given the painting, the allele of founder row k at site j maximises the robust
genotype log likelihood of the samples painted as carrying k at j, with each
sample's other painted homologue held at its current allele. Each site is
updated by coordinate ascent over single-row flips and two-row moves (a fixed
number of sweeps). The minimum gain is charged per changed cell (a hysteresis
rule, not a fixed prior on the assembled allele): a move is accepted only when
its gain reaches the minimum gain for every cell it changes (one for
a flip, two for a two-row move). A swap exchanges the different alleles of two rows
painted together at the site: it keeps the genotype of every sample painted
with that pair, so a single flip of either row loses likelihood on those
samples and only the swap corrects an allele carried by the wrong one of the
two rows. A pair flip changes the equal alleles of two rows painted
together: where both carry the wrong allele, their shared carriers' reads favour
neither single flip (under the robust error floor a heterozygote fits a homozygote's
reads little better than the wrong homozygote), and only the joint change reaches the
genotype the reads show. Unknown alleles are filled only by the fill rule below.

Move order: each sweep has a single-row flip phase and a two-row phase (swaps and pair flips). Moves are
scored against the state at the start of a round. Qualifying moves are applied in decision order (gain tie
classes using REFIT_TIE_QUANTUM and core.ties; content order inside a class, the canonical row indices) only
while they do not interact with an applied move. Interactions share a row or a co-painted partner whose score
changes; those moves are re-scored next round. A row changes at most once per phase and sweep. A sweep that
changes nothing ends the site. Scoring against a common start state prevents evaluation order from deciding
between interacting moves.

Ambiguous cells: two moves of one tie class that interact and exclude each other (after either move the other
no longer reaches its minimum gain) are alternatives the data do not separate. Typically two rows painted only
together could each carry the observed allele. Their cells are released unknown (-1, exported as missing)
instead of being decided by row order; the round is re-scored without them. In the single-row flip phase, every
multi-member tie class is checked before any flip is applied in that round, and all marked rows are released
together. In the two-row phase, conflict checking is intentionally top-tie-class-first (C_1-first): when the
highest-ranked tie class C_1 has two or more members, only C_1 is checked (releasing all marked rows together
and restarting the round if any conflict exists, otherwise applying its non-interacting members); when C_1 is a
singleton, the leading prefix of untouched singleton classes is applied in decision order, stopping before the
first multi-member class so an unambiguous higher-gain move is not blocked by a lower-gain tie. Tables with
-inf entries (from valid finite non-negative likelihoods; +inf and NaN are outside the contract) use an O(1)
``(finite_sum, ninf_count)`` accumulator, keeping total per-site work ``O(N + (S + 1) K^3 log K)``.

Filled cells: after the sweeps, an allele the painted panel left unknown is called when one
allele's robust log likelihood over the row's scoring carriers (partners with a called allele, or the row
itself) beats the other by the minimum gain and at least ``fill_min_supporters`` of those carriers favour
it on their own reads (by more than the tie quantum): the minimum of two favourable samples that local
selection and discovery also require, not their whole release rule.
Every fill of a site is decided against the post-sweep state and the fills are applied together, so no
fill depends on another; carriers whose partner allele is unknown give no evidence, as everywhere here.
Cells the tie rule released unknown in this pass are not filled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import prange

from ...core.kernels import kernel, overload_table, ro_view
from .parameters import (
    CARRIER_CLASS_EDGES,
    GAIN_BIN_WIDTH,
    GAIN_LIMIT,
    MINIMUM_CLASS_CELLS,
    REFIT_TIE_QUANTUM,
    REFIT_TIE_QUANTUM_PER_CARRIER,
    SITE_TILE,
)

# A move gain sums its carriers' log terms. Relative GL noise of 1e-6 moves one carrier's two terms by at most
# about 2e-6, so two gains with n carriers between them tie within max(REFIT_TIE_QUANTUM, n
# REFIT_TIE_QUANTUM_PER_CARRIER). Both quanta lie far below the 5-nat minimum gain. Gains within the band use
# content order. REFIT_TIE_QUANTUM also sets the per-carrier support margin for a fill; classes wider than
# WIDE_QUANTA keep value order.


# Supported layouts for typed stage routes.
_OVERLOADS = overload_table(
    {
        "_stable_argsort": "f64[1], ZI",
        "_tie_components": "f64[1], i64[1], ZI, i64[1]",
        "_decision_order": "f64[1], i64[1], ZI, b, i64[1]",
        "_flip_gain": "f64[3], A1RO, i64",
        "_painted_together": "b[2], i64, i64",
        "_apply_two_row": "A1, i64*3",
        "_carriers": "f64[2], f64[2], A1RO, i64",
        "_count": "f64",
        "_touch": "b[1], b[2], i64",
        "_table_is_finite": "f64[3]",
        "_fin_ninf_add": "f64, i64, f64",
        "_fin_ninf_sub": "f64, i64, f64",
        "_eval_log_diff": "f64, i64, f64, i64",
        "_shift_row_pair": "f64, i64, f64, i64, f64[3], i64*4",
        "_build_row_sums": "f64[3], A1, f64[1], i64[1], f64[1], i64[1]",
        "_row_flip_gain_o1": "i64, f64[3], A1, f64[1], i64[1], f64[1], i64[1], i64*2",
        "_two_row_gain_o1": "i64*3, f64[3], A1, f64[1], i64[1], f64[1], i64[1], i64*2",
        "_pair_curvature": "f64[3], A1, i64, i64",
        "_pair_support_delta": "f64[3], f64[3], b[2], i64*3, b",
        "_flip_conflicts_fast": (
            "f64[3], i8[2], i64, b[2], f64[3]*2, i64[1], f64[1]*2,"
            " b[1], i64[1]*2, ZI, f64[1], i64, b[1], b*2, f64[1], i64[1], f64[1], i64[1]"
        ),
        "_swap_conflicts_fast": (
            "f64[3], i8[2], i64, b[2], f64[3]*2, i64[1]*3, f64[1]*3,"
            " b[1]*2, i64[1], lit(1)|i64, f64[1], i64, b[1], i64[1], b*2, f64[1], i64[1], f64[1], i64[1]"
        ),
        "_refit_tile": (
            "i64, i8[2]:ro, i16[2], i16[2], f64[2]*3, f64[3]:ro, b[2]:ro, i64[1], f64[1], i64, b, i64, i64, f64[1], b,"
            " f64, i8[2], f64[2], b[1], i8[2], i32[2]"
        ),
        "_refit_kernel": (
            "i8[2]:ro, i16[2], i16[2], f64[2]*3, f64[3]:ro, b[2]:ro, i64[1], f64[1], i64, b, i64, i64, f64[1], b, f64"
        ),
        "_carrier_class": "i64",
        "_interpolated_threshold": "f64, f64[1]",
        "_support_ramp": "f64",
        "_passes": "f64, f64, b",
        "_support": "f64[3], f64[3], b[2], A1, i64, i64, b",
        "_start_gains": "i8[2]:ro, i16[2], i16[2], f64[2], f64[2], f64[3]:ro, b[2]:ro, i64[1], f64, f64, i64",
    },
    ZI="lit(0)|i64",
    A1="i8[1]:A|i8[1]",
    A1RO="i8[1]:A:?|i8[1]",
)


@kernel(overloads=_OVERLOADS["_stable_argsort"], cache=True, nogil=True)
def _stable_argsort(keys, n):
    """Indices 0..n-1 ordered by keys[:n] ascending, equal keys in index order (-0.0 ordered as +0.0) (A24-17)."""
    small = np.empty(n, dtype=np.float64)
    for i in range(n):
        small[i] = keys[i] + 0.0
    return np.argsort(small, kind="mergesort")


@kernel(overloads=_OVERLOADS["_tie_components"], cache=True, nogil=True)
def _tie_components(values, carriers, n, component):
    """Tie classes of n candidate gains: the connected components of the relation |g_i - g_j| <=
    max(REFIT_TIE_QUANTUM, (n_i + n_j) REFIT_TIE_QUANTUM_PER_CARRIER), which is the union of two interval
    relations: consecutive gains (in value order) within REFIT_TIE_QUANTUM, and intervals of radius
    n_i REFIT_TIE_QUANTUM_PER_CARRIER around each gain that overlap. Their edges (consecutive value-order pairs
    within the quantum; each candidate joined to the sweep frontier of the lower-end order it overlaps) are at most
    2 (n - 1); a depth-first labelling gives the components in O(n) after the two O(n log n) stable mergesorts. Neither the convention nor the
    candidates' listing order enters. component[i] receives the smallest index of i's component."""
    by_value = _stable_argsort(values, n)
    lower = np.empty(n, dtype=np.float64)
    for i in range(n):
        lower[i] = values[i] - carriers[i] * REFIT_TIE_QUANTUM_PER_CARRIER
    by_lower = _stable_argsort(lower, n)
    head = np.full(n, -1, dtype=np.int64)
    link = np.empty(4 * n, dtype=np.int64)
    target = np.empty(4 * n, dtype=np.int64)
    edges = 0
    for t in range(n - 1):
        i, j = by_value[t], by_value[t + 1]
        if values[j] - values[i] <= REFIT_TIE_QUANTUM:
            target[edges] = j
            link[edges] = head[i]
            head[i] = edges
            target[edges + 1] = i
            link[edges + 1] = head[j]
            head[j] = edges + 1
            edges += 2
    if n:
        frontier = by_lower[0]
        for t in range(1, n):
            i = by_lower[t]
            if lower[i] <= values[frontier] + carriers[frontier] * REFIT_TIE_QUANTUM_PER_CARRIER:
                target[edges] = i
                link[edges] = head[frontier]
                head[frontier] = edges
                target[edges + 1] = frontier
                link[edges + 1] = head[i]
                head[i] = edges + 1
                edges += 2
                if (
                    values[i] + carriers[i] * REFIT_TIE_QUANTUM_PER_CARRIER
                    > values[frontier] + carriers[frontier] * REFIT_TIE_QUANTUM_PER_CARRIER
                ):
                    frontier = i
            else:
                frontier = i
    for i in range(n):
        component[i] = -1
    stack = np.empty(n, dtype=np.int64)
    for root in range(n):
        if component[root] >= 0:
            continue
        component[root] = root
        stack[0] = root
        top = 1
        while top > 0:
            top -= 1
            x = stack[top]
            e = head[x]
            while e >= 0:
                y = target[e]
                if component[y] < 0:
                    component[y] = root
                    stack[top] = y
                    top += 1
                e = link[e]


@kernel(overloads=_OVERLOADS["_decision_order"], cache=True, nogil=True)
def _decision_order(values, carriers, n, reverse, classes):
    """Decision order of n candidate moves with gains values[:n] summing carriers[:n] carriers each (candidates
    listed in content order): exact gain descending; tie classes are leader-anchored balls (D08-20, aligned with
    core.ties: each unassigned leader v_lead captures subsequent candidates within max(REFIT_TIE_QUANTUM,
    (n_lead + n_j) * REFIT_TIE_QUANTUM_PER_CARRIER), where n_lead is the maximum carrier count among exact ties
    at v_lead so class membership never depends on ``reverse``, never chains unboundedly, and never triggers a
    wide-class collapse). Content (list) order inside a class; reversed under ``reverse``. classes[i] receives
    the class of candidate i. O(n log n) using stable mergesort and O(n) counting placement."""
    keys = np.empty(n, dtype=np.float64)
    for i in range(n):
        keys[i] = -values[n - 1 - i] if reverse else -values[i]
    order = _stable_argsort(keys, n)
    if reverse:
        for t in range(n):
            order[t] = n - 1 - order[t]
    segment_start = np.empty(n, dtype=np.int64)
    segment_end = np.empty(n, dtype=np.int64)
    in_content_order = np.zeros(n, dtype=np.bool_)
    start = 0
    while start < n:
        v_lead = values[order[start]]
        n_lead = carriers[order[start]]
        eq_end = start + 1
        while eq_end < n and values[order[eq_end]] == v_lead:
            if carriers[order[eq_end]] > n_lead:
                n_lead = carriers[order[eq_end]]
            eq_end += 1
        end = eq_end
        while end < n:
            cand = order[end]
            q_pair = max(REFIT_TIE_QUANTUM, (n_lead + carriers[cand]) * REFIT_TIE_QUANTUM_PER_CARRIER)
            if v_lead - values[cand] <= q_pair:
                end += 1
            else:
                break
        for t in range(start, end):
            classes[order[t]] = start
            segment_start[t] = start
            segment_end[t] = end
            in_content_order[t] = end - start > 1
        start = end
    # Content (list) order inside each tied class, in one pass over the candidates in list order (a counting
    # placement instead of a sort per class, O(n)).
    position = np.empty(n, dtype=np.int64)
    for t in range(n):
        position[order[t]] = t
    filled = np.zeros(n, dtype=np.int64)
    arranged = order.copy()
    for i in range(n):
        t = position[i]
        if in_content_order[t]:
            first = segment_start[t]
            k = filled[first]
            filled[first] += 1
            if reverse:
                arranged[segment_end[t] - 1 - k] = i
            else:
                arranged[first + k] = i
    return arranged


@kernel(overloads=_OVERLOADS["_flip_gain"], cache=True, nogil=True)
def _flip_gain(table, alleles, row):
    """Log-likelihood change from flipping called row `row` (partners' alleles held)."""
    ll0 = table[row, row, 0]
    ll1 = table[row, row, 2]
    for partner in range(len(alleles)):
        other = alleles[partner]
        if partner == row or other < 0:
            continue
        lo, hi = min(row, partner), max(row, partner)
        ll0 += table[lo, hi, other]
        ll1 += table[lo, hi, other + 1]
    return ll1 - ll0 if alleles[row] == 0 else ll0 - ll1


@kernel(overloads=_OVERLOADS["_painted_together"], cache=True, nogil=True)
def _painted_together(together, a, b):
    """Rows a and b share a painted sample at the site (or are the same row)."""
    return a == b or together[min(a, b), max(a, b)]


@kernel(overloads=_OVERLOADS["_apply_two_row"], cache=True, nogil=True)
def _apply_two_row(alleles, a, b, kind):
    """Applies a two-row move to ``alleles`` (swap: exchange; pair flip: both flipped)."""
    if kind == 0:
        alleles[a], alleles[b] = alleles[b], alleles[a]
    else:
        alleles[a] = 1 - alleles[a]
        alleles[b] = 1 - alleles[b]


@kernel(overloads=_OVERLOADS["_carriers"], cache=True, nogil=True)
def _carriers(count_low, count_high, alleles, row):
    """Expected scoring carriers a flip of ``row`` sums: its own pair's samples and those of partners with a called
    allele, each counted by its posterior mass of the row (``count_low[a, b]`` sums the masses of the lower row a of
    pair a <= b, ``count_high[a, b]`` those of the upper row b; a = b counts once in ``count_low``)."""
    total = count_low[row, row]
    for partner in range(len(alleles)):
        if partner == row or alleles[partner] < 0:
            continue
        if row < partner:
            total += count_low[row, partner]
        else:
            total += count_high[partner, row]
    return total


@kernel(overloads=_OVERLOADS["_count"], cache=True, inline="always", nogil=True)
def _count(expected):
    """An expected count of carriers or supporters rounded to the nearest integer (an integer count is itself), the
    count the carrier classes and the supporter minimum read."""
    return np.int64(math.floor(expected + 0.5))


@kernel(overloads=_OVERLOADS["_touch"], cache=True, nogil=True)
def _touch(touched, together, row):
    """Marks `row` and every row painted together with it at the site."""
    touched[row] = True
    for partner in range(len(touched)):
        lo, hi = min(row, partner), max(row, partner)
        if together[lo, hi]:
            touched[partner] = True


@kernel(overloads=_OVERLOADS["_table_is_finite"], cache=True, inline="always", nogil=True)
def _table_is_finite(table):
    """Whether every reachable entry of the upper-triangular pair table is finite (skipping unused ``table[a, a, 1]``)."""
    founders = table.shape[0]
    for a in range(founders):
        if not (np.isfinite(table[a, a, 0]) and np.isfinite(table[a, a, 2])):
            return False
        for b in range(a + 1, founders):
            for g in range(3):
                if not np.isfinite(table[a, b, g]):
                    return False
    return True


@kernel(overloads=_OVERLOADS["_fin_ninf_add"], cache=True, inline="always", nogil=True)
def _fin_ninf_add(fin, ninf, val):
    """Add ``val`` to a ``(finite_sum, ninf_count)`` accumulator; ``ninf = -1`` is a sticky sentinel for ``+inf``/``NaN``.

    Precondition: input genotype likelihoods are finite and non-negative, so ``val`` lies in ``[-inf, +inf)``.
    Synthetic ``+inf`` or ``NaN`` entries collapse into the sticky sentinel ``ninf = -1`` and yield ``NaN``.
    """
    if ninf < 0:
        return np.nan, np.int64(-1)
    if np.isfinite(val):
        return fin + val, ninf
    if val < 0.0:
        return fin, ninf + np.int64(1)
    return np.nan, np.int64(-1)


@kernel(overloads=_OVERLOADS["_fin_ninf_sub"], cache=True, inline="always", nogil=True)
def _fin_ninf_sub(fin, ninf, val):
    """Subtract a previously added ``val`` in ``[-inf, +inf)`` from ``(finite_sum, ninf_count)``.

    Precondition: same finite non-negative likelihood contract as ``_fin_ninf_add``; ``ninf = -1`` stays sticky
    even after subtracting the ``+inf``/``NaN`` term that triggered it.
    """
    if ninf < 0:
        return np.nan, np.int64(-1)
    if np.isfinite(val):
        return fin - val, ninf
    if val < 0.0:
        return fin, ninf - np.int64(1)
    return np.nan, np.int64(-1)


@kernel(overloads=_OVERLOADS["_eval_log_diff"], cache=True, inline="always", nogil=True)
def _eval_log_diff(fin_new, ninf_new, fin_old, ninf_old):
    """Exact log-likelihood gain ``new - old`` from ``(finite_sum, ninf_count)`` pairs (``NaN`` on ``-inf - -inf`` or sentinel)."""
    if ninf_new < 0 or ninf_old < 0:
        return np.nan
    if ninf_new == 0 and ninf_old == 0:
        return fin_new - fin_old
    if ninf_new == 0:
        return np.inf
    if ninf_old == 0:
        return -np.inf
    return np.nan


@kernel(overloads=_OVERLOADS["_shift_row_pair"], cache=True, inline="always", nogil=True)
def _shift_row_pair(cf, cn, af, an, table, row, xr, partner, xp):
    """Shift ``row``'s ``(cur, alt)`` accumulators when called ``partner != row`` flips from ``xp`` to ``1 - xp``."""
    nxr = 1 - xr
    nxp = 1 - xp
    lo, hi = (row, partner) if row < partner else (partner, row)
    cf, cn = _fin_ninf_sub(cf, cn, table[lo, hi, xr + xp])
    cf, cn = _fin_ninf_add(cf, cn, table[lo, hi, xr + nxp])
    af, an = _fin_ninf_sub(af, an, table[lo, hi, nxr + xp])
    af, an = _fin_ninf_add(af, an, table[lo, hi, nxr + nxp])
    return cf, cn, af, an


@kernel(overloads=_OVERLOADS["_build_row_sums"], cache=True, nogil=True)
def _build_row_sums(table, alleles, cur_fin, cur_ninf, alt_fin, alt_ninf):
    """Fill per-row ``(cur_fin, cur_ninf, alt_fin, alt_ninf)`` log-likelihood sums over called partners in O(K^2)."""
    founders = alleles.shape[0]
    for row in range(founders):
        xr = np.int64(alleles[row])
        if xr < 0:
            cur_fin[row] = 0.0
            cur_ninf[row] = 0
            alt_fin[row] = 0.0
            alt_ninf[row] = 0
            continue
        nxr = 1 - xr
        f0, n0 = _fin_ninf_add(0.0, np.int64(0), table[row, row, 2 * xr])
        f1, n1 = _fin_ninf_add(0.0, np.int64(0), table[row, row, 2 * nxr])
        for partner in range(founders):
            if partner == row or alleles[partner] < 0:
                continue
            xp = np.int64(alleles[partner])
            lo, hi = (row, partner) if row < partner else (partner, row)
            f0, n0 = _fin_ninf_add(f0, n0, table[lo, hi, xr + xp])
            f1, n1 = _fin_ninf_add(f1, n1, table[lo, hi, nxr + xp])
        cur_fin[row], cur_ninf[row], alt_fin[row], alt_ninf[row] = f0, n0, f1, n1


@kernel(overloads=_OVERLOADS["_row_flip_gain_o1"], cache=True, nogil=True)
def _row_flip_gain_o1(row, table, alleles, cur_fin, cur_ninf, alt_fin, alt_ninf, p1, p2):
    """Exact O(1) flip gain of called ``row`` after flipping disjoint called partner(s) ``p1``, ``p2`` (``-1``: none)."""
    xr = np.int64(alleles[row])
    cf, cn, af, an = cur_fin[row], cur_ninf[row], alt_fin[row], alt_ninf[row]
    if p1 >= 0:
        cf, cn, af, an = _shift_row_pair(cf, cn, af, an, table, row, xr, p1, np.int64(alleles[p1]))
    if p2 >= 0:
        cf, cn, af, an = _shift_row_pair(cf, cn, af, an, table, row, xr, p2, np.int64(alleles[p2]))
    return _eval_log_diff(af, an, cf, cn)


@kernel(overloads=_OVERLOADS["_two_row_gain_o1"], cache=True, nogil=True)
def _two_row_gain_o1(a, b, kind, table, alleles, cur_fin, cur_ninf, alt_fin, alt_ninf, p1, p2):
    """Exact O(1) two-row gain (swap ``kind == 0``, pair flip ``kind == 1``) after flipping disjoint called
    partner(s) ``p1``, ``p2`` (``-1``: none). Matches sequential ``flip(a) + flip(b)`` for ``kind == 1`` (so
    ``table[a, b, 1] == -inf`` yields ``NaN``) and cancels the shared ``{a, b}`` dosage for ``kind == 0``.

    Precondition: ``table`` entries lie in ``[-inf, +inf)`` (logs of finite non-negative genotype likelihoods;
    ``+inf`` or ``NaN`` entries trigger the sticky ``ninf = -1`` sentinel and return ``NaN``).
    """
    xa, xb = np.int64(alleles[a]), np.int64(alleles[b])
    if xa < 0 or xb < 0 or (kind == 0) != (xa != xb):
        return -np.inf
    nxa, nxb = 1 - xa, 1 - xb
    lo_ab, hi_ab = (a, b) if a < b else (b, a)
    cf_a, cn_a = _fin_ninf_sub(cur_fin[a], cur_ninf[a], table[lo_ab, hi_ab, xa + xb])
    af_a, an_a = _fin_ninf_sub(alt_fin[a], alt_ninf[a], table[lo_ab, hi_ab, nxa + xb])
    cf_b, cn_b = _fin_ninf_sub(cur_fin[b], cur_ninf[b], table[lo_ab, hi_ab, xa + xb])
    af_b, an_b = _fin_ninf_sub(alt_fin[b], alt_ninf[b], table[lo_ab, hi_ab, xa + nxb])
    if p1 >= 0:
        xp1 = np.int64(alleles[p1])
        cf_a, cn_a, af_a, an_a = _shift_row_pair(cf_a, cn_a, af_a, an_a, table, a, xa, p1, xp1)
        cf_b, cn_b, af_b, an_b = _shift_row_pair(cf_b, cn_b, af_b, an_b, table, b, xb, p1, xp1)
    if p2 >= 0:
        xp2 = np.int64(alleles[p2])
        cf_a, cn_a, af_a, an_a = _shift_row_pair(cf_a, cn_a, af_a, an_a, table, a, xa, p2, xp2)
        cf_b, cn_b, af_b, an_b = _shift_row_pair(cf_b, cn_b, af_b, an_b, table, b, xb, p2, xp2)
    if kind == 0:
        return _eval_log_diff(af_a, an_a, cf_a, cn_a) + _eval_log_diff(af_b, an_b, cf_b, cn_b)
    het_ab = table[lo_ab, hi_ab, nxa + xb]
    f_cf, f_cn = _fin_ninf_add(cf_a, cn_a, table[lo_ab, hi_ab, xa + xb])
    f_af, f_an = _fin_ninf_add(af_a, an_a, het_ab)
    s_cf, s_cn = _fin_ninf_add(cf_b, cn_b, het_ab)
    s_af, s_an = _fin_ninf_add(af_b, an_b, table[lo_ab, hi_ab, nxa + nxb])
    return _eval_log_diff(f_af, f_an, f_cf, f_cn) + _eval_log_diff(s_af, s_an, s_cf, s_cn)


@kernel(overloads=_OVERLOADS["_pair_curvature"], cache=True, nogil=True)
def _pair_curvature(table, alleles, u, v):
    """Delta_uv: the change of row u's flip gain when row v flips (u != v, both called), which equals the change of
    v's flip gain when u flips. With t = table[min(u, v), max(u, v)] and s = x_u + x_v it is the second difference
    t[2 - s] - t[1 + x_u - x_v] - t[1 - x_u + x_v] + t[s] (zero unless u and v are painted together). Hence a
    two-row move (both rows flip) gains flip_gain(u) + flip_gain(v) + Delta_uv, and after a move flipping rows V a
    row's flip gain is its old one plus its Delta with every row of V (both rows must be called)."""
    lo, hi = min(u, v), max(u, v)
    xu = np.int64(alleles[u])
    xv = np.int64(alleles[v])
    total = xu + xv
    return table[lo, hi, 2 - total] - table[lo, hi, 1 + xu - xv] - table[lo, hi, 1 - xu + xv] + table[lo, hi, total]


@kernel(overloads=_OVERLOADS["_pair_support_delta"], cache=True, inline="always", nogil=True)
def _pair_support_delta(favour, favour_high, together, row, partner, old_partner_allele, up):
    """Change in row's favouring-carrier support when partner flips away from old_partner_allele."""
    if partner == row:
        return 0.0
    lo, hi = min(row, partner), max(row, partner)
    if not together[lo, hi]:
        return 0.0
    new_allele = 1 - old_partner_allele
    dir_off = 0 if up else 1
    if row == lo:
        return favour[lo, hi, 2 * new_allele + dir_off] - favour[lo, hi, 2 * old_partner_allele + dir_off]
    return favour_high[lo, hi, 2 * new_allele + dir_off] - favour_high[lo, hi, 2 * old_partner_allele + dir_off]


@kernel(overloads=_OVERLOADS["_flip_conflicts_fast"], cache=True, nogil=True)
def _flip_conflicts_fast(
    table, refit, site, together, favour, favour_high, cand_a, cand_gain, cand_sup, cand_need, cand_class, order, n,
    cand_thr, move_supporters, marked, signed, finite, cur_fin, cur_ninf, alt_fin, alt_ninf,
):
    """Flip tie-class conflict detector: O(1) curvature step for finite tables, exact O(1) ``(finite_sum, ninf_count)``
    flip-gain evaluation when non-finite table entries exist (A24-17 unified single kernel, O(K^2) per round)."""
    marked[:] = False
    found = False
    column = refit[:, site]
    start = 0
    while start < n:
        end = start + 1
        while end < n and cand_class[order[end]] == cand_class[order[start]]:
            end += 1
        for p in range(start, end):
            for q in range(p + 1, end):
                i, j = order[p], order[q]
                ri, rj = cand_a[i], cand_a[j]
                if not _painted_together(together, ri, rj):
                    continue
                if finite:
                    d = _pair_curvature(table, column, ri, rj)
                    gj = cand_gain[j] + d
                    gi = cand_gain[i] + d
                else:
                    gj = _row_flip_gain_o1(rj, table, column, cur_fin, cur_ninf, alt_fin, alt_ninf, ri, np.int64(-1))
                    gi = _row_flip_gain_o1(ri, table, column, cur_fin, cur_ninf, alt_fin, alt_ninf, rj, np.int64(-1))
                ok = _passes(gj, cand_thr[j], signed) and _passes(gi, cand_thr[i], signed)
                if ok and move_supporters > 0:
                    xi = np.int64(column[ri])
                    xj = np.int64(column[rj])
                    if cand_need[j]:
                        sj = cand_sup[j] + _pair_support_delta(favour, favour_high, together, rj, ri, xi, xj == 0)
                        if _count(sj) < move_supporters:
                            ok = False
                    if ok and cand_need[i]:
                        si = cand_sup[i] + _pair_support_delta(favour, favour_high, together, ri, rj, xj, xi == 0)
                        if _count(si) < move_supporters:
                            ok = False
                if not ok:
                    marked[ri] = True
                    marked[rj] = True
                    found = True
        start = end
    return found


@kernel(overloads=_OVERLOADS["_swap_conflicts_fast"], cache=True, nogil=True)
def _swap_conflicts_fast(
    table, refit, site, together, favour, favour_high, cand_a, cand_b, cand_kind, cand_gain, cand_sup_a, cand_sup_b,
    cand_need_a, cand_need_b, order, end, cand_thr, move_supporters, marked, row_uses, signed, finite,
    cur_fin, cur_ninf, alt_fin, alt_ninf,
):
    """Single top-tie-class (``order[:end]``) two-row conflict detector: O(1) curvature + certified-pair ``safe[]``
    pruning for finite tables, exact O(1) ``(finite_sum, ninf_count)`` gain evaluation when non-finite entries exist.
    Because unshared members satisfy ``|D_1| <= K/2`` and shared-row vertices are released permanently, total work is
    O(|D_1|^2 + |D_1| * |Sh_1|) per round (O(K^3) per sweep, amortized O(K^3) across all releasing rounds)."""
    marked[:] = False
    if end <= 1:
        return False
    found = False
    column = refit[:, site]
    for p in range(end):
        i = order[p]
        row_uses[cand_a[i]] += 1
        row_uses[cand_b[i]] += 1
    has_disjoint = False
    for p in range(end):
        i = order[p]
        if row_uses[cand_a[i]] > 1 or row_uses[cand_b[i]] > 1:
            marked[cand_a[i]] = True
            marked[cand_b[i]] = True
            found = True
        else:
            has_disjoint = True
    if has_disjoint:
        k = column.shape[0]
        n_unsafe = 0
        if finite:
            lowest = np.zeros(k)
            lowest_sup = np.zeros(k)
            for v in range(k):
                if row_uses[v] == 0:
                    continue
                up_v = column[v] == 0
                for u in range(k):
                    if u != v and row_uses[u] > 0 and _painted_together(together, u, v):
                        d = _pair_curvature(table, column, v, u)
                        if d < lowest[v]:
                            lowest[v] = d
                        if move_supporters > 0:
                            ds = _pair_support_delta(favour, favour_high, together, v, u, np.int64(column[u]), up_v)
                            if ds < lowest_sup[v]:
                                lowest_sup[v] = ds
            safe = np.zeros(end, dtype=np.bool_)
            unsafe = np.empty(end, dtype=np.int64)
            sup_floor = float(move_supporters) - 0.5 + 1e-9
            for p in range(end):
                i = order[p]
                a1, b1 = cand_a[i], cand_b[i]
                bound = cand_gain[i] + 2.0 * (lowest[a1] + lowest[b1])
                is_safe = _passes(bound, cand_thr[i], signed)
                if is_safe and move_supporters > 0:
                    if cand_need_a[i] and cand_sup_a[i] + 2.0 * lowest_sup[a1] < sup_floor:
                        is_safe = False
                    elif cand_need_b[i] and cand_sup_b[i] + 2.0 * lowest_sup[b1] < sup_floor:
                        is_safe = False
                safe[p] = is_safe
                if not is_safe:
                    unsafe[n_unsafe] = p
                    n_unsafe += 1
        else:
            safe = np.empty(0, dtype=np.bool_)
            unsafe = np.empty(0, dtype=np.int64)
        if (not finite) or n_unsafe > 0:
            for p in range(end):
                i = order[p]
                a1, b1 = cand_a[i], cand_b[i]
                if row_uses[a1] > 1 or row_uses[b1] > 1 or (marked[a1] and marked[b1]):
                    continue
                p_safe = finite and safe[p]
                count = n_unsafe if p_safe else end
                for t in range(count):
                    q = unsafe[t] if p_safe else t
                    if q == p:
                        continue
                    j = order[q]
                    a2, b2 = cand_a[j], cand_b[j]
                    if not (
                        _painted_together(together, a1, a2)
                        or _painted_together(together, a1, b2)
                        or _painted_together(together, b1, a2)
                        or _painted_together(together, b1, b2)
                    ):
                        continue
                    if finite:
                        w = (
                            _pair_curvature(table, column, a2, a1)
                            + _pair_curvature(table, column, a2, b1)
                            + _pair_curvature(table, column, b2, a1)
                            + _pair_curvature(table, column, b2, b1)
                        )
                        g2 = cand_gain[j] + w
                        g1 = cand_gain[i] + w
                    else:
                        g2 = _two_row_gain_o1(
                            a2, b2, cand_kind[j], table, column, cur_fin, cur_ninf, alt_fin, alt_ninf, a1, b1,
                        )
                        g1 = _two_row_gain_o1(
                            a1, b1, cand_kind[i], table, column, cur_fin, cur_ninf, alt_fin, alt_ninf, a2, b2,
                        )
                    ok = _passes(g2, cand_thr[j], signed) and _passes(g1, cand_thr[i], signed)
                    if ok and move_supporters > 0:
                        xa1 = np.int64(column[a1])
                        xb1 = np.int64(column[b1])
                        xa2 = np.int64(column[a2])
                        xb2 = np.int64(column[b2])
                        if cand_need_a[j]:
                            sa2 = (
                                cand_sup_a[j]
                                + _pair_support_delta(favour, favour_high, together, a2, a1, xa1, xa2 == 0)
                                + _pair_support_delta(favour, favour_high, together, a2, b1, xb1, xa2 == 0)
                            )
                            if _count(sa2) < move_supporters:
                                ok = False
                        if ok and cand_need_b[j]:
                            sb2 = (
                                cand_sup_b[j]
                                + _pair_support_delta(favour, favour_high, together, b2, a1, xa1, xb2 == 0)
                                + _pair_support_delta(favour, favour_high, together, b2, b1, xb1, xb2 == 0)
                            )
                            if _count(sb2) < move_supporters:
                                ok = False
                        if ok and cand_need_a[i]:
                            sa1 = (
                                cand_sup_a[i]
                                + _pair_support_delta(favour, favour_high, together, a1, a2, xa2, xa1 == 0)
                                + _pair_support_delta(favour, favour_high, together, a1, b2, xb2, xa1 == 0)
                            )
                            if _count(sa1) < move_supporters:
                                ok = False
                        if ok and cand_need_b[i]:
                            sb1 = (
                                cand_sup_b[i]
                                + _pair_support_delta(favour, favour_high, together, b1, a2, xa2, xb1 == 0)
                                + _pair_support_delta(favour, favour_high, together, b1, b2, xb2, xb1 == 0)
                            )
                            if _count(sb1) < move_supporters:
                                ok = False
                    if not ok:
                        marked[a1] = True
                        marked[b1] = True
                        marked[a2] = True
                        marked[b2] = True
                        found = True
                        break
    for p in range(end):
        i = order[p]
        row_uses[cand_a[i]] = 0
        row_uses[cand_b[i]] = 0
    return found



@kernel(overloads=_OVERLOADS["_passes"], cache=True, inline="always", nogil=True)
def _passes(gain, required, signed):
    """A move qualifies: signed (4.21), its penalised gain (likelihood gain minus the signed class penalty: a departure
    from the painted call pays t, a return to it regains t, ADVICE2 15.1 item 4) exceeds the tie quantum, with no
    separate positive-likelihood condition; otherwise 4.20's form, a positive gain of at least the threshold."""
    if signed:
        return gain - required > REFIT_TIE_QUANTUM
    return gain > 0.0 and gain >= required


@kernel(overloads=_OVERLOADS["_carrier_class"], cache=True, inline="always", nogil=True)
def _carrier_class(carriers):
    """Carrier class of a cell by its scoring carriers n (CARRIER_CLASS_EDGES): 0 for n = 1, 1 for 2, 2 for 3-4,
    3 for 5-8, 4 for 9-16, 5 for 17-32, 6 for 33 or more; -1 without a carrier."""
    if carriers < 1:
        return -1
    index = 0
    for edge in CARRIER_CLASS_EDGES:
        if carriers >= edge:
            index += 1
    return index


# log2 carrier-count anchors for continuous threshold interpolation across CARRIER_CLASS_EDGES (D08-20).
_CLASS_LOG2_ANCHORS = (
    0.0,                 # class 0: 1 carrier
    1.0,                 # class 1: 2 carriers
    math.log2(3.5),      # class 2: 3-4 carriers
    math.log2(6.5),      # class 3: 5-8 carriers
    math.log2(12.5),     # class 4: 9-16 carriers
    math.log2(24.5),     # class 5: 17-32 carriers
    math.log2(48.5),     # class 6: 33+ carriers
)


@kernel(overloads=_OVERLOADS["_interpolated_threshold"], cache=True, inline="always", nogil=True)
def _interpolated_threshold(carriers, thresholds):
    """Continuous log2(carriers) prior penalty across carrier classes (D08-20), eliminating step jumps at
    CARRIER_CLASS_EDGES (2.5, 4.5, 8.5, 16.5, 32.5). Preserves the single-carrier identification floor
    (carriers < 1.5 -> thresholds[0], which is +inf in production unless single_carrier=True)."""
    n_thr = len(thresholds)
    if n_thr == 0 or carriers < 0.5:
        return np.inf
    if carriers < 1.5:
        t0 = thresholds[0]
        if not np.isfinite(t0) or n_thr == 1 or carriers <= 1.0:
            return t0
        t1 = thresholds[1]
        if not np.isfinite(t1):
            return t0
        u = math.log2(carriers)
        return t0 + u * (t1 - t0)
    if n_thr == 1:
        return thresholds[0]
    if carriers <= 2.0:
        t0 = thresholds[0]
        t1 = thresholds[1]
        if np.isfinite(t0) and np.isfinite(t1):
            u = math.log2(carriers)
            return t0 + u * (t1 - t0)
        return t1
    x = math.log2(carriers)
    last = n_thr - 1
    # Piecewise-linear interpolation across the finite class anchors [1..last] in log2(carriers).
    a0 = _CLASS_LOG2_ANCHORS[1]
    t_prev = thresholds[1]
    for idx in range(2, n_thr):
        a1 = _CLASS_LOG2_ANCHORS[idx] if idx < 7 else (_CLASS_LOG2_ANCHORS[6] + float(idx - 6))
        t_cur = thresholds[idx]
        if x <= a1:
            if not (np.isfinite(t_prev) and np.isfinite(t_cur)):
                return t_cur if x > 0.5 * (a0 + a1) else t_prev
            frac = (x - a0) / (a1 - a0)
            return t_prev + frac * (t_cur - t_prev)
        a0 = a1
        t_prev = t_cur
    return thresholds[last]


@kernel(overloads=_OVERLOADS["_support_ramp"], cache=True, inline="always", nogil=True)
def _support_ramp(diff):
    """C^1 smoothstep carrier-support indicator centered at REFIT_TIE_QUANTUM (0 for diff <= 0.5q, 1 for >= 1.5q)."""
    lo = 0.5 * REFIT_TIE_QUANTUM
    if diff <= lo:
        return 0.0
    hi = 1.5 * REFIT_TIE_QUANTUM
    if diff >= hi:
        return 1.0
    u = (diff - lo) / REFIT_TIE_QUANTUM
    return u * u * (3.0 - 2.0 * u)


@kernel(overloads=_OVERLOADS["_support"], cache=True, nogil=True)
def _support(favour, favour_high, together, alleles, row, exclude, up):
    """Expected carriers whose own reads favour raising (``up``) or lowering row ``row``'s allele, its partners held at
    ``alleles``: its own-pair (homozygous) carriers and those of called partners other than ``exclude`` (-1: none),
    each counted by its posterior mass of the row (``favour`` for the lower row of a pair, ``favour_high`` for the
    upper)."""
    total = 0.0
    if together[row, row]:
        total += favour[row, row, 0 if up else 1]
    for partner in range(len(alleles)):
        other = alleles[partner]
        if partner == row or partner == exclude or other < 0:
            continue
        lo, hi = min(row, partner), max(row, partner)
        if together[lo, hi]:
            if row == lo:
                total += favour[lo, hi, 2 * other + (0 if up else 1)]
            else:
                total += favour_high[lo, hi, 2 * other + (0 if up else 1)]
    return total


@kernel(overloads=_OVERLOADS["_start_gains"], cache=True, parallel=True, nogil=True)
def _start_gains(calls, first, second, mass_first, mass_second, likelihoods, observed, evidence_sites, low, width,
                 bins):
    """int64 [tiles, classes, bins]: per site tile, the histogram of the single-flip gains of the painted panel's
    called cells by carrier class (_carrier_class), the gains at the painted state (the refit's start), in bins of
    ``width`` nats from ``low`` with a separate zero bin (tails clipped). Integer counts summed by tile, so the prior
    estimated from them is the same on any thread count. The table is _refit_kernel's (same arithmetic)."""
    founders, sites = calls.shape
    samples = first.shape[0]
    tiles = (sites + SITE_TILE - 1) // SITE_TILE
    histogram = np.zeros((tiles, len(CARRIER_CLASS_EDGES) + 1, bins), dtype=np.int64)
    for tile in prange(tiles):
        table = np.zeros((founders, founders, 3), dtype=np.float64)
        count_low = np.zeros((founders, founders), dtype=np.float64)
        count_high = np.zeros((founders, founders), dtype=np.float64)
        for site in range(tile * SITE_TILE, min(sites, (tile + 1) * SITE_TILE)):
            table[:] = 0.0
            count_low[:] = 0.0
            count_high[:] = 0.0
            column = evidence_sites[site]
            carried = False
            for sample in range(samples):
                a, b = first[sample, site], second[sample, site]
                if a < 0 or b < 0 or not observed[sample, column]:
                    continue
                mass_a, mass_b = mass_first[sample, site], mass_second[sample, site]
                if a > b:
                    a, b = b, a
                    mass_a, mass_b = mass_b, mass_a
                table[a, b, 0] += math.log(likelihoods[sample, column, 0])
                table[a, b, 1] += math.log(likelihoods[sample, column, 1])
                table[a, b, 2] += math.log(likelihoods[sample, column, 2])
                count_low[a, b] += mass_a
                if a != b:
                    count_high[a, b] += mass_b
                carried = True
            if not carried:
                continue
            for row in range(founders):
                if calls[row, site] < 0:
                    continue
                index = _carrier_class(_count(_carriers(count_low, count_high, calls[:, site], row)))
                if index < 0:
                    continue
                value = _flip_gain(table, calls[:, site], row)
                if not np.isfinite(value):
                    continue
                # Exactly neutral evidence has zero score for every discordance coefficient.
                # Keep the existing half-bin centres for all nonzero gains, symmetrically clipped.
                centre = bins // 2
                distance = min(centre, 1 + int(math.floor(min(abs(value), -low) / width)))
                position = centre + (distance if value > 0.0 else -distance if value < 0.0 else 0)
                histogram[tile, index, position] += 1
    return histogram


@kernel(overloads=_OVERLOADS["_refit_tile"], cache=True, nogil=True)
def _refit_tile(
    tile,
    calls,
    first,
    second,
    mass_first,
    mass_second,
    pair_mass,
    likelihoods,
    observed,
    evidence_sites,
    thresholds,
    sweeps,
    reverse,
    move_supporters,
    fill_supporters,
    cohort_alt,
    signed,
    release_log_odds,
    refit,
    gain,
    guard,
    cell_class,
    certificate,
):
    founders, sites = calls.shape
    samples = first.shape[0]
    table = np.zeros((founders, founders, 3), dtype=np.float64)
    together = np.zeros((founders, founders), dtype=np.bool_)
    flipped = np.zeros(founders, dtype=np.bool_)
    swapped = np.zeros(founders, dtype=np.bool_)
    touched = np.zeros(founders, dtype=np.bool_)
    cand_a = np.empty(founders * founders, dtype=np.int64)
    cand_b = np.empty(founders * founders, dtype=np.int64)
    cand_gain = np.empty(founders * founders, dtype=np.float64)
    cand_thr = np.empty(founders * founders, dtype=np.float64)
    cand_post = np.empty(founders * founders, dtype=np.float64)
    cand_sup_a = np.empty(founders * founders, dtype=np.float64)
    cand_sup_b = np.empty(founders * founders, dtype=np.float64)
    cand_need_a = np.empty(founders * founders, dtype=np.bool_)
    cand_need_b = np.empty(founders * founders, dtype=np.bool_)
    threshold = np.empty(founders, dtype=np.float64)
    withhold = np.zeros(founders, dtype=np.bool_)
    cand_class = np.empty(founders * founders, dtype=np.int64)
    cand_kind = np.empty(founders * founders, dtype=np.int64)
    cand_n = np.empty(founders * founders, dtype=np.int64)
    row_carriers = np.zeros(founders, dtype=np.float64)
    favour = np.zeros((founders, founders, 6), dtype=np.float64)
    favour_high = np.zeros((founders, founders, 4), dtype=np.float64)
    pair_count = np.zeros((founders, founders), dtype=np.float64)
    count_high = np.zeros((founders, founders), dtype=np.float64)
    flip_gain = np.zeros(founders, dtype=np.float64)
    sup_up = np.empty(founders, dtype=np.float64)
    sup_dn = np.empty(founders, dtype=np.float64)
    cur_fin = np.empty(founders, dtype=np.float64)
    cur_ninf = np.empty(founders, dtype=np.int64)
    alt_fin = np.empty(founders, dtype=np.float64)
    alt_ninf = np.empty(founders, dtype=np.int64)
    row_uses = np.zeros(founders, dtype=np.int64)
    for site in range(tile * SITE_TILE, min(sites, (tile + 1) * SITE_TILE)):
        table[:] = 0.0
        together[:] = False
        favour[:] = 0.0
        favour_high[:] = 0.0
        pair_count[:] = 0.0
        count_high[:] = 0.0
        column = evidence_sites[site]
        carried = False
        for sample in range(samples):
            a, b = first[sample, site], second[sample, site]
            if a < 0 or b < 0 or not observed[sample, column]:
                continue
            # Posterior masses (science.refit.weights.carrier_masses): of each track's row and of the pair.
            mass_a, mass_b, mass_ab = mass_first[sample, site], mass_second[sample, site], pair_mass[sample, site]
            if mass_ab <= 0.0 and mass_a <= 0.0 and mass_b <= 0.0:
                continue
            if a > b:
                a, b = b, a
                mass_a, mass_b = mass_b, mass_a
            l0 = math.log(likelihoods[sample, column, 0])
            l1 = math.log(likelihoods[sample, column, 1])
            l2 = math.log(likelihoods[sample, column, 2])
            table[a, b, 0] += l0
            table[a, b, 1] += l1
            table[a, b, 2] += l2
            # Each favouring carrier counts its mass of the row whose cell it supports (a single-row change) or
            # of the pair (the two-step change of a pair flip, which needs both rows), weighted continuously
            # across REFIT_TIE_QUANTUM via _support_ramp (D08-20).
            if a == b:
                w_up = _support_ramp(l2 - l0)
                if w_up > 0.0:
                    favour[a, b, 0] += mass_a * w_up
                w_dn = _support_ramp(l0 - l2)
                if w_dn > 0.0:
                    favour[a, b, 1] += mass_a * w_dn
            else:
                w10 = _support_ramp(l1 - l0)
                if w10 > 0.0:
                    favour[a, b, 0] += mass_a * w10
                    favour_high[a, b, 0] += mass_b * w10
                w01 = _support_ramp(l0 - l1)
                if w01 > 0.0:
                    favour[a, b, 1] += mass_a * w01
                    favour_high[a, b, 1] += mass_b * w01
                w21 = _support_ramp(l2 - l1)
                if w21 > 0.0:
                    favour[a, b, 2] += mass_a * w21
                    favour_high[a, b, 2] += mass_b * w21
                w12 = _support_ramp(l1 - l2)
                if w12 > 0.0:
                    favour[a, b, 3] += mass_a * w12
                    favour_high[a, b, 3] += mass_b * w12
                # Two-step changes (a pair flip of two rows painted together): 2 over 0, 0 over 2.
                w20 = _support_ramp(l2 - l0)
                if w20 > 0.0:
                    favour[a, b, 4] += mass_ab * w20
                w02 = _support_ramp(l0 - l2)
                if w02 > 0.0:
                    favour[a, b, 5] += mass_ab * w02
            together[a, b] = True
            pair_count[a, b] += mass_a
            if a != b:
                count_high[a, b] += mass_b
            carried = True
        if not carried:
            continue
        # With zero likelihoods at epsilon=0, the flip-gain identity can evaluate inf - inf
        # even when a swap has finite direct gain because its shared dosage is unchanged.
        # Homozygote dosage 1 (table[a, a, 1]) is never read and does not trigger the non-finite path.
        finite = _table_is_finite(table)
        # Thresholds of the called cells, fixed at the painted state (ADVICE2 12.3), interpolated continuously in
        # log2(expected carriers) across carrier classes (D08-20).
        for row in range(founders):
            threshold[row] = np.inf
            if refit[row, site] >= 0:
                w_car = _carriers(pair_count, count_high, refit[:, site], row)
                index = _carrier_class(_count(w_car))
                cell_class[row, site] = index
                if index >= 0:
                    threshold[row] = _interpolated_threshold(w_car, thresholds)
        last_moved = False
        for _ in range(sweeps):
            moved = False
            flipped[:] = False
            swapped[:] = False
            # Flip phase: rounds of non-interacting flips judged against the round's start state.
            while True:
                n = 0
                for row in range(founders):
                    if flipped[row] or refit[row, site] < 0:
                        continue
                    delta = _flip_gain(table, refit[:, site], row)
                    departs = refit[row, site] == calls[row, site]
                    need_sup = (not signed) or departs
                    required = threshold[row] if need_sup else -threshold[row]
                    if _passes(delta, required, signed):
                        sup = (
                            _support(favour, favour_high, together, refit[:, site], row, np.int64(-1), refit[row, site] == 0)
                            if (need_sup and move_supporters > 0)
                            else 0.0
                        )
                        if (not need_sup) or _count(sup) >= move_supporters:
                            cand_a[n] = row
                            cand_gain[n] = delta
                            cand_thr[n] = required
                            cand_post[n] = delta - required
                            cand_sup_a[n] = sup
                            cand_need_a[n] = need_sup
                            cand_n[n] = _count(_carriers(pair_count, count_high, refit[:, site], row))
                            n += 1
                if n == 0:
                    break
                order = _decision_order(cand_post if signed else cand_gain, cand_n, n, reverse, cand_class)
                if n > 1 and not finite:
                    _build_row_sums(table, refit[:, site], cur_fin, cur_ninf, alt_fin, alt_ninf)
                if n > 1 and _flip_conflicts_fast(
                    table, refit, site, together, favour, favour_high, cand_a, cand_gain, cand_sup_a,
                    cand_need_a, cand_class, order, n, cand_thr, move_supporters, touched, signed, finite,
                    cur_fin, cur_ninf, alt_fin, alt_ninf,
                ):
                    for row in range(founders):
                        if touched[row]:
                            refit[row, site] = -1
                            gain[row, site] = 0.0
                            moved = True
                    continue
                touched[:] = False
                for t in order:
                    row = cand_a[t]
                    if touched[row]:
                        continue
                    refit[row, site] = 1 - refit[row, site]
                    gain[row, site] = cand_gain[t]
                    flipped[row] = True
                    moved = True
                    _touch(touched, together, row)
            # Two-row moves act on co-painted rows: unequal alleles swap, equal alleles flip jointly. Both
            # change two cells and require twice the per-cell minimum gain. Rounds follow the flip-phase
            # rule, with pairs in (a, b) order.
            while True:
                n = 0
                for row in range(founders):
                    if refit[row, site] >= 0:
                        row_carriers[row] = _carriers(pair_count, count_high, refit[:, site], row)
                        if finite:
                            flip_gain[row] = _flip_gain(table, refit[:, site], row)
                if not finite:
                    _build_row_sums(table, refit[:, site], cur_fin, cur_ninf, alt_fin, alt_ninf)
                sup_ready = False
                for a in range(founders):
                    if swapped[a]:
                        continue
                    xa = refit[a, site]
                    if xa < 0:
                        continue
                    for b in range(a + 1, founders):
                        if swapped[b] or not together[a, b]:
                            continue
                        xb = refit[b, site]
                        if xb < 0:
                            continue
                        kind = 0 if xa != xb else 1
                        # Both rows flip: the joint gain is their flip gains plus the pair curvature.
                        if finite:
                            delta = flip_gain[a] + flip_gain[b] + _pair_curvature(table, refit[:, site], a, b)
                        else:
                            delta = _two_row_gain_o1(
                                a, b, kind, table, refit[:, site], cur_fin, cur_ninf, alt_fin, alt_ninf,
                                np.int64(-1), np.int64(-1),
                            )
                        depart_a = xa == calls[a, site]
                        depart_b = xb == calls[b, site]
                        need_a = (not signed) or depart_a
                        need_b = (not signed) or depart_b
                        required = (threshold[a] if need_a else -threshold[a]) + (
                            threshold[b] if need_b else -threshold[b]
                        )
                        if not _passes(delta, required, signed):
                            continue
                        # Support per cell (ADVICE2 15.1 item 7), at the round's start state: each departing cell
                        # needs move_supporters of its own row's carriers favouring it; a sample painted with both
                        # rows counts for both cells in a joint flip (its dosage changes 0 <-> 2) and for neither
                        # in a swap (its dosage does not change). A return needs no support.
                        if (need_a or need_b) and move_supporters > 0:
                            if not sup_ready:
                                for row in range(founders):
                                    if refit[row, site] >= 0:
                                        sup_up[row] = _support(favour, favour_high, together, refit[:, site], row,
                                                               np.int64(-1), np.bool_(True))
                                        sup_dn[row] = _support(favour, favour_high, together, refit[:, site], row,
                                                               np.int64(-1), np.bool_(False))
                                sup_ready = True
                            up_a = xa == 0
                            up_b = xb == 0
                            support_a = (sup_up[a] if up_a else sup_dn[a]) - favour[
                                a, b, 2 * xb + (0 if up_a else 1)
                            ]
                            support_b = (sup_up[b] if up_b else sup_dn[b]) - favour_high[
                                a, b, 2 * xa + (0 if up_b else 1)
                            ]
                            if kind == 1:
                                shared = favour[a, b, 4 if up_a else 5]
                                support_a += shared
                                support_b += shared
                        else:
                            support_a = 0.0
                            support_b = 0.0
                        if ((not need_a) or _count(support_a) >= move_supporters) and (
                            (not need_b) or _count(support_b) >= move_supporters
                        ):
                            cand_thr[n] = required
                            cand_post[n] = delta - required
                            cand_a[n] = a
                            cand_b[n] = b
                            cand_kind[n] = kind
                            cand_gain[n] = delta
                            cand_sup_a[n] = support_a
                            cand_sup_b[n] = support_b
                            cand_need_a[n] = need_a
                            cand_need_b[n] = need_b
                            cand_n[n] = _count(row_carriers[a]) + _count(row_carriers[b])
                            n += 1
                if n == 0:
                    break
                order = _decision_order(cand_post if signed else cand_gain, cand_n, n, reverse, cand_class)
                # Top-tie-class-first (C_1-first): check C_1 only if multi-member; otherwise apply the leading
                # prefix of untouched singleton classes and stop before the first multi-member class.
                c1_end = 1
                while c1_end < n and cand_class[order[c1_end]] == cand_class[order[0]]:
                    c1_end += 1
                if c1_end > 1:
                    if _swap_conflicts_fast(
                        table, refit, site, together, favour, favour_high, cand_a, cand_b, cand_kind, cand_gain,
                        cand_sup_a, cand_sup_b, cand_need_a, cand_need_b, order, c1_end, cand_thr,
                        move_supporters, touched, row_uses, signed, finite, cur_fin, cur_ninf, alt_fin, alt_ninf,
                    ):
                        for row in range(founders):
                            if touched[row]:
                                refit[row, site] = -1
                                gain[row, site] = 0.0
                                moved = True
                        continue
                    apply_end = c1_end
                else:
                    apply_end = 1
                    while apply_end < n:
                        if apply_end + 1 < n and cand_class[order[apply_end + 1]] == cand_class[order[apply_end]]:
                            break
                        apply_end += 1
                touched[:] = False
                for p in range(apply_end):
                    t = order[p]
                    a, b = cand_a[t], cand_b[t]
                    if touched[a] or touched[b]:
                        continue
                    _apply_two_row(refit[:, site], a, b, cand_kind[t])
                    gain[a, site] = cand_gain[t]
                    gain[b, site] = cand_gain[t]
                    swapped[a] = True
                    swapped[b] = True
                    moved = True
                    _touch(touched, together, a)
                    _touch(touched, together, b)
            last_moved = moved
            if not moved:
                break
        guard[site] = last_moved
        if signed:
            for row in range(founders):
                if refit[row, site] < 0:
                    continue
                departs = refit[row, site] == calls[row, site]
                required = threshold[row] if departs else -threshold[row]
                if _passes(_flip_gain(table, refit[:, site], row), required, signed):
                    if (not departs) or _count(_support(
                        favour, favour_high, together, refit[:, site], row, np.int64(-1), refit[row, site] == 0
                    )) >= move_supporters:
                        certificate[0, site] += 1
                    else:
                        certificate[1, site] += 1
        # Fills: cells unknown in the painted panel, decided against the post-sweep state
        # and applied together (module docstring).
        n = 0
        for row in range(founders):
            if calls[row, site] >= 0 or refit[row, site] >= 0:
                continue
            ll0 = 0.0
            ll1 = 0.0
            up = 0.0
            down = 0.0
            carriers = 0.0
            if together[row, row]:
                ll0 += table[row, row, 0]
                ll1 += table[row, row, 2]
                up += favour[row, row, 0]
                down += favour[row, row, 1]
                carriers += pair_count[row, row]
            for partner in range(founders):
                other = refit[partner, site]
                if partner == row or other < 0:
                    continue
                lo, hi = min(row, partner), max(row, partner)
                if not together[lo, hi]:
                    continue
                ll0 += table[lo, hi, other]
                ll1 += table[lo, hi, other + 1]
                if row == lo:
                    up += favour[lo, hi, 2 * other]
                    down += favour[lo, hi, 2 * other + 1]
                    carriers += pair_count[lo, hi]
                else:
                    up += favour_high[lo, hi, 2 * other]
                    down += favour_high[lo, hi, 2 * other + 1]
                    carriers += count_high[lo, hi]
            index = _carrier_class(_count(carriers))
            if index < 0:
                continue
            fill_thr = _interpolated_threshold(carriers, thresholds)
            # Posterior log odds of allele 1 with the cohort's allele frequency as the prior (ADVICE2 12.2).
            rho = min(max(cohort_alt[column], 1e-12), 1.0 - 1e-12)
            posterior = ll1 - ll0 + math.log(rho / (1.0 - rho))
            if posterior > REFIT_TIE_QUANTUM and posterior >= fill_thr and _count(up) >= fill_supporters:
                cand_a[n] = row
                cand_b[n] = 1
                cand_gain[n] = ll1 - ll0
                cand_n[n] = index
                n += 1
            elif (
                -posterior > REFIT_TIE_QUANTUM
                and -posterior >= fill_thr
                and _count(down) >= fill_supporters
            ):
                cand_a[n] = row
                cand_b[n] = 0
                cand_gain[n] = ll0 - ll1
                cand_n[n] = index
                n += 1
        for t in range(n):
            refit[cand_a[t], site] = cand_b[t]
            gain[cand_a[t], site] = cand_gain[t]
            cell_class[cand_a[t], site] = cand_n[t]
        if signed and n > 0:
            for row in range(founders):
                if refit[row, site] < 0 or calls[row, site] < 0:
                    continue
                departs = refit[row, site] == calls[row, site]
                required = threshold[row] if departs else -threshold[row]
                if _passes(_flip_gain(table, refit[:, site], row), required, signed) and (
                    (not departs)
                    or _count(_support(favour, favour_high, together, refit[:, site], row, np.int64(-1),
                                       refit[row, site] == 0))
                    >= move_supporters
                ):
                    certificate[2, site] += 1
        # Release: a cell the refit decides keeps its allele only when that allele's posterior log odds against
        # the other reach ``release_log_odds`` (the error budget of a released call). For a called cell with a
        # class prior, the prior favours the painted call (+t if kept, -t if changed); a fill has a flat prior;
        # the carriers' reads add minus the flip gain. Every decision is taken against the same final allele
        # column, then the failing cells are released unknown together (masking one cell first would drop the
        # reads of carriers whose partner it is from the next row's gain). A called cell without a class prior
        # (one carrier, or no carrier) is not the refit's to decide and keeps its upstream call here; the caller
        # withholds a one-carrier call from publication and inference (withhold_unidentified).
        final_alleles = refit[:, site].copy()
        for row in range(founders):
            allele = final_alleles[row]
            if allele < 0:
                withhold[row] = False
                continue
            if calls[row, site] < 0:
                # A24-10: use the cohort allele prior consistently with the fill step (0.0 when cohort_alt == 0.5).
                rho = min(max(cohort_alt[column], 1e-12), 1.0 - 1e-12)
                log_prior = math.log(rho / (1.0 - rho))
                prior = log_prior if allele == 1 else -log_prior
            elif np.isfinite(threshold[row]):
                prior = threshold[row] if allele == calls[row, site] else -threshold[row]
            else:
                withhold[row] = False
                continue
            # Undefined odds (both alleles at zero likelihood, reachable only with a zero-rate channel) withhold.
            withhold[row] = not (prior - _flip_gain(table, final_alleles, row) >= release_log_odds)
        for row in range(founders):
            if withhold[row]:
                refit[row, site] = -1

@kernel(overloads=_OVERLOADS["_refit_kernel"], cache=True, parallel=True, nogil=True)
def _refit_kernel(
    calls,
    first,
    second,
    mass_first,
    mass_second,
    pair_mass,
    likelihoods,
    observed,
    evidence_sites,
    thresholds,
    sweeps,
    reverse,
    move_supporters,
    fill_supporters,
    cohort_alt,
    signed,
    release_log_odds,
):
    """Coordinate ascent per site on a founder-pair log-likelihood table.

    4.21 acceptance (ADVICE2 section 12): a called cell of carrier class c (_carrier_class of its scoring carriers
    at the painted state) changes when the move's gain is positive and reaches ``thresholds[c]`` = log((1 - p_c) /
    p_c) (the sum of its two cells' thresholds for a two-row move), and at least ``move_supporters`` carriers' own
    reads favour the change (``favour``; a pair flip also counts the shared {a, b} carriers whose reads favour the two-step change of
    their dosage). An unknown cell is filled when its posterior log odds, the likelihood difference plus the cohort
    log odds log(rho / (1 - rho)) (``cohort_alt`` rho per evidence column), reach the threshold of its class, with
    ``fill_supporters`` favouring carriers. ``signed`` (4.21): a move's prior cost is signed, t for a cell leaving its
    painted call and -t for one returning to it (ADVICE2 12.3), a move qualifies when its likelihood gain exceeds that
    cost, supporters are required of departures only (a return restores the painted call), and moves are ordered and
    tied by their posterior gains (gain minus cost); unsigned, every change pays t and needs a positive gain. Production passes the same count for both (RefitParameters.min_supporters);
    a constant threshold, no move supporters and a flat prior (rho = 1/2) give 4.20's rule exactly. Returns (refit, gain, guard bool [L]: sites still moving at the last sweep,
    cell_class int8 [K, L]: the class each threshold came from, -1 for an uncalled or uncarried cell).

    ``table[a, b, g]`` (a <= b) sums log P'(reads | dosage g), P' the mixed likelihoods (the painting's outlier
    rate against the cohort law, science.shared.observation),
    over observed samples painted with the unordered pair {a, b}; a row's
    objective then needs only its partners' current alleles. ``favour[a, b]``
    counts those samples whose own reads favour one dosage over the next (a < b:
    1 over 0, 0 over 1, 2 over 1, 1 over 2; a == b: 2 over 0, 0 over 2) by more
    than the tie quantum, the supporters of a fill (module docstring). Pairs whose
    partner allele is unknown contribute nothing, as do unpainted tracks. Each
    sweep tries the single-row flips (accepted at a gain >= minimum_gain),
    then the swaps of two rows with different alleles that are painted
    together at the site (``together[a, b]``: some sample painted {a, b} is
    observed there), accepted at a gain >= 2 x minimum_gain because it changes
    two cells; moves are judged against the round's start state in decision
    order (module docstring). Per site (both finite and non-finite tables, skipping unused ``table[a, a, 1]`` in the
    finiteness check): O(N + K^2) to fill and check the table, then per round O(K^2) for row carriers, flip gains (or
    per-row ``(finite_sum, ninf_count)`` sums when non-finite), lazy per-row ``sup_up``/``sup_dn`` support sums, and the
    O(1) two-row gains and supports of the P co-painted pairs (P <= min(N, K (K - 1) / 2)), plus O(n log n) to order n
    qualifying moves via mergesort (_stable_argsort). A round applies at least one move or releases at least two
    alleles, so a phase has at most K (flip) or K/2 (two-row) applying rounds per sweep and at most K/2 releasing
    rounds per site across all sweeps. Conflict tests: flip phase O(K^2) per round (O(1) curvature or
    _row_flip_gain_o1); two-row phase is top-tie-class-first (C_1-first) — if C_1 is a singleton, apply the leading
    prefix of untouched singleton classes and stop at the first multi-member class; otherwise conflict-check and act on
    C_1 only (_swap_conflicts_fast, keeping finite-table ``safe[]`` certification). Because unshared members satisfy
    |D_1| <= K/2 and shared-row vertices are released permanently, conflict tests take O(K^2) per round for D_1 x D_1
    plus O(K^3) amortized across the entire site for D_1 x Sh_1. Total O(N + (S + 1) K^3 log K) per site over S sweeps
    (O(N + (S + 1) K^3) excluding mergesort) for both finite and non-finite tables. Fills and release add O(K^2) per
    site. SITE_TILE-site tiles in parallel.
    """
    founders, sites = calls.shape
    refit = calls.copy()
    gain = np.zeros((founders, sites), dtype=np.float64)
    guard = np.zeros(sites, dtype=np.bool_)
    cell_class = np.full((founders, sites), -1, dtype=np.int8)
    # Residual certificate per site (ADVICE2 15.1 item 5): [0] single-row moves still eligible and supported after the
    # sweeps (zero unless the guard cut the site off), [1] moves refused by support alone at the end (the discarded
    # repairs), [2] moves eligible and supported after the terminal fills.
    certificate = np.zeros((3, sites), dtype=np.int32)
    tiles = (sites + SITE_TILE - 1) // SITE_TILE
    for tile in prange(tiles):
        _refit_tile(
            np.int64(tile), calls, first, second, mass_first, mass_second, pair_mass,
            likelihoods, observed, evidence_sites, thresholds, sweeps, reverse,
            move_supporters, fill_supporters, cohort_alt, signed, release_log_odds,
            refit, gain, guard, cell_class, certificate,
        )
    return refit, gain, guard, cell_class, certificate


def withhold_unidentified(calls: np.ndarray, cell_class: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """int8 [K, L]: ``calls`` (the refit's matrix) with every called cell the refit scores but cannot identify released
    unknown.

    A cell is scored when it has scoring carriers (``cell_class`` >= 0) and identified when its carrier class has a
    finite prior (``thresholds[cell_class]`` finite); the kernel releases an identified cell by its budget test. A
    scored cell without a finite prior (one scoring carrier: a wrong allele and a sample that does not carry the row
    are the same observation, fr02) keeps local selection's call in the kernel, released at that stage's search level
    (0.85 with two supporters), not at the budget: it is published unknown. A cell without a scoring carrier is not
    scored and keeps its upstream call: the export withholds it unless a painted carrier (pooled member sets
    included) observes it. The caller also masks every withheld cell in the inference panel read by the reference decode
    and family phase. Elementwise in K and L; independent of which allele is called.
    """
    calls = np.asarray(calls, dtype=np.int8)
    cell_class = np.asarray(cell_class, dtype=np.int64)
    finite = np.isfinite(np.asarray(thresholds, dtype=np.float64))
    unidentified = (cell_class >= 0) & ~finite[np.maximum(cell_class, 0)]
    return np.where(unidentified, -1, calls).astype(np.int8)


def _masses(first: np.ndarray, masses: np.ndarray | None) -> np.ndarray:
    """float64 [N, L] posterior masses of the carriers (a writable C-contiguous copy, the declared layout); None: every
    carrier certain (mass 1, the integer counts)."""
    if masses is None:
        return np.ones(first.shape, dtype=np.float64)
    return np.array(masses, dtype=np.float64, order="C")


def _match_lik_obs(likelihoods: np.ndarray, observed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return zero-copy read-only C-contiguous views of ``likelihoods`` and ``observed`` for single ``:ro`` overloads."""
    return (
        ro_view(np.ascontiguousarray(likelihoods, dtype=np.float64)),
        ro_view(np.ascontiguousarray(observed, dtype=np.bool_)),
    )


def start_gain_histogram(
    calls: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    likelihoods: np.ndarray,
    observed: np.ndarray,
    evidence_sites: np.ndarray,
    mass_first: np.ndarray | None = None,
    mass_second: np.ndarray | None = None,
) -> np.ndarray:
    """int64 [classes, bins]: the painted panel's start-state single-flip gains by carrier class (_start_gains),
    bins of GAIN_BIN_WIDTH nats over [-GAIN_LIMIT, GAIN_LIMIT], the classes of the expected carrier counts;
    arguments as refit_alleles."""
    first = np.require(first, dtype=np.int16, requirements=("C", "W"))
    bins = 2 * int(round(GAIN_LIMIT / GAIN_BIN_WIDTH)) + 1
    mass_first, mass_second = _masses(first, mass_first), _masses(first, mass_second)
    lik, obs = _match_lik_obs(likelihoods, observed)
    histogram = _start_gains(
        ro_view(np.ascontiguousarray(calls, dtype=np.int8)),
        first,
        np.require(second, dtype=np.int16, requirements=("C", "W")),
        mass_first,
        mass_second,
        lik,
        obs,
        np.require(evidence_sites, dtype=np.int64, requirements=("C", "W")),
        -GAIN_LIMIT,
        GAIN_BIN_WIDTH,
        bins,
    )
    return histogram.sum(axis=0)


# Hierarchical Empirical-Bayes borrowing scale (informative pseudo-cells from neighboring carrier classes)
# and conservative Beta(1, 1 + beta_prior) pseudo-negative count preventing small-sample collapse without a
# MINIMUM_CLASS_CELLS = 4096 discontinuity (D08-09).
_EB_NEIGHBOR_CELLS = float(MINIMUM_CLASS_CELLS) / 8.0   # 512 informative pseudo-cells
_EB_CONSERVATIVE_NEG = 64.0


def _prior_score(p: float, gains: np.ndarray, counts: np.ndarray, beta_neg: float = 0.0) -> float:
    """d/dp of sum counts log(1 - p + p exp(G)) + beta_neg log(1 - p) (overflow-safe for large G)."""
    large = gains > 30.0
    shrunk = np.exp(-gains[large])
    value = float(np.sum(counts[large] * (1.0 - shrunk) / (p + (1.0 - p) * shrunk)))
    x = np.exp(gains[~large])
    value += float(np.sum(counts[~large] * (x - 1.0) / ((1.0 - p) + p * x)))
    if beta_neg > 0.0:
        value -= beta_neg / (1.0 - p)
    return value


@dataclass(frozen=True)
class AcceptancePriors:
    """The per-contig discordance coefficients and class penalties of the refit (ADVICE2 15.1 items 1 and 2).

    classes: the base group index of every carrier class (CARRIER_CLASS_EDGES order; class 0, one carrier, never
    departs: penalty +inf, group -1 unless single_carrier=True); cells and positive int64 [7] start-state cells and
    cells with a positive gain per carrier class; coefficient float64 [7] the hierarchical Empirical-Bayes discordance
    coefficient c (the maximiser of the regularized start-state mixture likelihood: a working coefficient, not a
    probability that a call is wrong) and penalty float64 [7] log((1 - c) / c); bound bool [7] the coefficient at
    the lower bound or at 1/2; floor the lower bound."""

    classes: tuple[int, ...]
    cells: np.ndarray
    positive: np.ndarray
    coefficient: np.ndarray
    penalty: np.ndarray
    bound: np.ndarray
    floor: float

    @property
    def threshold(self) -> np.ndarray:
        """The class penalties, in the kernel's argument order."""
        return self.penalty


def class_priors(
    histogram: np.ndarray, *, base_groups: tuple[tuple[int, ...], ...] | None = None, single_carrier: bool = False
) -> AcceptancePriors:
    """Hierarchical Empirical-Bayes discordance coefficients c on [0.5 / max(scored cells, MINIMUM_CLASS_CELLS), 1/2]
    maximising the concave mixture log-likelihood sum log(1 - c + c exp(G)) with smooth local neighbor borrowing
    across carrier classes and a constant conservative pseudo-negative prior (D08-09, eliminating the discrete
    MINIMUM_CLASS_CELLS = 4096 pooling and ``reached`` collapse cliffs). Neutral cells affect only the
    run-wide lower bound. Borrowing and the score use informative (G != 0) counts only. Penalty log((1 - c) / c).
    Development arms only: ``base_groups`` groups carrier classes explicitly; ``single_carrier`` fits class 0."""
    histogram = np.asarray(histogram, dtype=np.int64)
    classes = histogram.shape[0]
    offsets = np.arange(histogram.shape[1]) - 0.5 * (histogram.shape[1] - 1)
    if histogram.shape[1] % 2:
        offsets -= 0.5 * np.sign(offsets)
    centres = offsets * GAIN_BIN_WIDTH
    cells = histogram.sum(axis=1)
    positive = histogram[:, centres > 0].sum(axis=1)
    floor = 0.5 / max(int(cells.sum()), MINIMUM_CLASS_CELLS)

    groups: list[list[int]] = [list(g) for g in base_groups] if base_groups is not None else [[i] for i in range(1, classes)]
    if single_carrier:
        groups = [[0]] + groups

    # Informative-only (G != 0) per-group histograms preserve exact invariance to neutral zero-gain cells.
    info_mask = centres != 0.0
    group_info = []
    for group in groups:
        h = histogram[group].sum(axis=0).astype(np.float64)
        h[~info_mask] = 0.0
        group_info.append(h)

    merged = [-1] * classes
    coefficient = np.full(classes, np.nan)
    penalty = np.full(classes, np.inf)
    bound = np.zeros(classes, dtype=bool)
    n_groups = len(groups)
    # Precompute exp(+-centres) once across all groups (exact match to _prior_score; F119).
    large_all = centres > 30.0
    exp_neg_all = np.exp(-np.where(large_all, centres, 0.0))
    exp_pos_all = np.exp(np.where(large_all, 0.0, centres))
    for number, group in enumerate(groups):
        own = group_info[number]
        # Smooth local Empirical-Bayes borrowing from neighboring carrier classes weighted by exp(-|d|).
        nb = np.zeros_like(own)
        for other in range(n_groups):
            if other == number:
                continue
            nb += math.exp(-abs(number - other)) * group_info[other]
        n_nb = float(nb.sum())
        counts = own + (_EB_NEIGHBOR_CELLS / (_EB_NEIGHBOR_CELLS + n_nb)) * nb if n_nb > 0.0 else own
        used = counts > 0.0
        c = floor
        if used.any():
            used_l = used & large_all
            used_s = used & ~large_all
            s_l = exp_neg_all[used_l]
            om_s = 1.0 - s_l
            w_l = counts[used_l]
            x_s = exp_pos_all[used_s]
            xm1 = x_s - 1.0
            w_s = counts[used_s]
            # Constant conservative pseudo-negative count smooths small total-cell runs continuously toward floor
            # without depending on zero-gain cells or jumping at MINIMUM_CLASS_CELLS.
            beta_neg = _EB_CONSERVATIVE_NEG

            def _score_and_deriv(p_val: float) -> tuple[float, float]:
                val = 0.0
                der = 0.0
                if w_l.size:
                    ratio_l = om_s / (p_val + (1.0 - p_val) * s_l)
                    val += float(np.dot(w_l, ratio_l))
                    der -= float(np.dot(w_l, ratio_l * ratio_l))
                if w_s.size:
                    ratio_s = xm1 / ((1.0 - p_val) + p_val * x_s)
                    val += float(np.dot(w_s, ratio_s))
                    der -= float(np.dot(w_s, ratio_s * ratio_s))
                if beta_neg > 0.0:
                    inv_omp = 1.0 / (1.0 - p_val)
                    val -= beta_neg * inv_omp
                    der -= beta_neg * inv_omp * inv_omp
                return val, der

            f_lo, d_lo = _score_and_deriv(floor)
            if f_lo <= 0.0:
                c = floor
            else:
                f_hi, _ = _score_and_deriv(0.5)
                if f_hi >= 0.0:
                    c = 0.5
                else:
                    # Strictly decreasing score (strictly concave mixture LL): safeguarded Newton-bisection.
                    low, high = floor, 0.5
                    p_cur = floor - f_lo / d_lo if d_lo < 0.0 else 0.5 * (low + high)
                    if not (low < p_cur < high) or (low > 0.0 and p_cur <= 10.0 * low and high > 1e4 * low):
                        p_cur = math.sqrt(low * high) if (low > 0.0 and high > 4.0 * low) else 0.5 * (low + high)
                    for _ in range(64):
                        f_cur, d_cur = _score_and_deriv(p_cur)
                        if f_cur == 0.0:
                            low = high = p_cur
                            break
                        if f_cur > 0.0:
                            low = p_cur
                        else:
                            high = p_cur
                        if high - low <= 4.0 * float(np.spacing(max(p_cur, floor))):
                            break
                        p_next = p_cur - f_cur / d_cur if d_cur < 0.0 else 0.5 * (low + high)
                        if f_cur > 0.0 and p_next <= low:
                            p_probe = min(high, low + 4.0 * float(np.spacing(max(low, floor))))
                            if p_probe <= low:
                                break
                            if _score_and_deriv(p_probe)[0] <= 0.0:
                                high = p_probe
                                break
                            low = p_probe
                        elif f_cur < 0.0 and p_next >= high:
                            p_probe = max(low, high - 4.0 * float(np.spacing(max(high, floor))))
                            if p_probe >= high:
                                break
                            if _score_and_deriv(p_probe)[0] >= 0.0:
                                low = p_probe
                                break
                            high = p_probe
                        elif f_cur > 0.0 and low > 0.0 and high > 1e4 * low and 1.25 * p_cur <= p_next <= 4.0 * p_cur:
                            p_next = math.sqrt(low * high)
                        if not (low < p_next < high):
                            p_next = math.sqrt(low * high) if (low > 0.0 and high > 4.0 * low) else 0.5 * (low + high)
                        p_cur = p_next
                    c = 0.5 * (low + high)
        for index in group:
            merged[index] = number
            coefficient[index] = c
            penalty[index] = math.log((1.0 - c) / c)
            bound[index] = c <= floor or c >= 0.5
    return AcceptancePriors(tuple(merged), cells, positive, coefficient, penalty, bound, floor)


def refit_alleles(
    calls: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    likelihoods: np.ndarray,
    observed: np.ndarray,
    evidence_sites: np.ndarray,
    *,
    thresholds: np.ndarray,
    cohort_alt: np.ndarray,
    coordinate_sweeps: int,
    min_supporters: int,
    fill_supporters: int | None = None,
    release_log_odds: float = float("-inf"),
    reverse: bool = False,
    signed: bool = True,
    mass_first: np.ndarray | None = None,
    mass_second: np.ndarray | None = None,
    pair_mass: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Refit a K-by-L allele matrix (-1 unknown; filled only by the fill rule) given painted rows.

    ``first``/``second`` int16[N, L]: founder rows of the two painted tracks at
    each panel site (-1 unknown); ``likelihoods`` float64[N, L_e, 3] the
    finite non-negative mixed likelihoods (science.shared.observation; logs lie in ``[-inf, +inf)``) and ``observed`` bool[N, L_e] on the evidence site axis;
    ``evidence_sites`` int64[L] maps panel sites to it; ``thresholds`` float64 [7] per carrier class
    (class_priors); ``release_log_odds``: a carried called cell is released only when its allele's posterior log odds
    against the other reach it (the error budget of a released call; -inf releases every cell); ``cohort_alt`` float64 [L_e] the cohort alternative-allele frequency (the fills' prior);
    ``min_supporters`` favouring carriers for every change, fills included unless ``fill_supporters`` is given;
    ``signed`` False gives every change the same cost (4.20's form; the legacy arm of gate G7 and the reference tests).
    ``mass_first``/``mass_second`` float64[N, L]: each track's posterior mass of its row (the painting's held-out mass
    of the stored pairs containing the row; science.refit.weights), ``pair_mass`` float64[N, L] the mass of the
    painted pair; every carrier count (carrier class, favouring and fill supporters) is the expected count of the
    masses rounded to the nearest integer (_count), so None (mass 1 everywhere) gives the integer counts. The masses
    enter only the counts: the cell likelihoods already carry the pair mass (science.refit.run).
    Returns the refit matrix, the accepted gain per cell (zero where unchanged; a cell flipped twice keeps its
    last gain), the sweep-guard sites, the carrier class of every cell and the residual certificate int32 [3, L]
    (_refit_kernel).
    """
    first = np.require(first, dtype=np.int16, requirements=("C", "W"))
    lik, obs = _match_lik_obs(likelihoods, observed)
    return _refit_kernel(
        ro_view(np.ascontiguousarray(calls, dtype=np.int8)),
        first,
        np.require(second, dtype=np.int16, requirements=("C", "W")),
        _masses(first, mass_first),
        _masses(first, mass_second),
        _masses(first, pair_mass),
        lik,
        obs,
        np.require(evidence_sites, dtype=np.int64, requirements=("C", "W")),
        np.require(thresholds, dtype=np.float64, requirements=("C", "W")),
        int(coordinate_sweeps),
        bool(reverse),
        int(min_supporters),
        int(min_supporters if fill_supporters is None else fill_supporters),
        np.require(cohort_alt, dtype=np.float64, requirements=("C", "W")),
        bool(signed),
        float(release_log_odds),
    )
