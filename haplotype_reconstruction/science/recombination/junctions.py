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
  overlapping reported intervals. For each meiosis decidable across a locus, y = parity of its calls there.
  y = s XOR f: s ~ Bernoulli(q) is a real change of transmitted homologue across the locus, f (prior 1/2, one per
  parent) a frame flip of the parent shared by all its children. Ordinary recombination, hotspots included,
  bounds q by a ceiling h (a point hotspot plus the background map rate across the locus); a junction does not.
  Mixing statistic: log sup_q L(q) - log sup_{q<=h} L(q) (all-or-none patterns are explained by f). The two
  ends of a displaced or inverted segment switch in the same meioses: the pairing statistic compares y at a
  second locus predicted from the first (up to a discordance probability e) with independent switching there,
  takes the smaller of the two directions and subtracts log(number of locus pairs tested on the chromosome).
  Likelihood ratios are conditional on the calls, not calibrated posterior odds. Under the explicit convention
  reversal (the ``reverse`` argument; core.ties) the report's exact ties (best paired locus, profile
  maximum on the switch grid, nearest supplied breakpoint) go to the last candidate instead of the first; the
  positive-score and flag thresholds are kept.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.recombination import JunctionLocus
from ...core.kernels import kernel, overload_table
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
        odd: NDArray[np.int64]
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

_SWITCH_LOG_P = np.log(SWITCH_GRID)[:, None]
_SWITCH_LOG_1MP = np.log1p(-SWITCH_GRID)[:, None]
_DISCORDANCE_LOG_P = np.log(DISCORDANCE_GRID)[:, None]
_DISCORDANCE_LOG_1MP = np.log1p(-DISCORDANCE_GRID)[:, None]


_OVERLOADS = overload_table(
    {
        "_decidable_matrix": "f64[1]:ro*2, f64[2]:ro, i64[1]:ro",
        "_mixture_maximum": "f64[2], i64[1]*2, i64, f64[1]",
        "_pair_codes": "b[2], i64[2], i64[1]*2, i64*2, i64[1]*3",
        "_pairing_scores": "b[2], i64[2], i64[1]*2, f64[2], i64[1], f64[2], i64[1], b",
        "_used_pair_codes": "b[2], i64[2], i64[1]*2, i64",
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
    excluded = np.zeros(len(positions), dtype=bool)
    cuts = []
    for start, end in intervals:
        lo, hi = int(start), int(end) + 1
        for edges in bin_edges:
            if len(edges) == 0:
                continue
            overlap = edges[0] < hi and edges[-1] > lo
            if overlap:
                first = cast("int | np.integer", max(np.searchsorted(edges, lo, side="right") - 1, 0))
                last = cast("int | np.integer", min(np.searchsorted(edges, hi, side="left"), len(edges) - 1))
                lo, hi = min(lo, int(edges[first])), max(hi, int(edges[last]))
        excluded |= (positions >= lo) & (positions < hi)
        cuts.append(hi)
    counter = np.searchsorted(np.sort(np.asarray(cuts, dtype=np.int64)), positions, side="right")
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
    left = rows[:, 0][:, None]
    right = rows[:, 1][:, None]
    return np.any((segments[:, 0][None, :] <= left) & (right <= segments[:, 1][None, :]), axis=1)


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
    loci_sorted = True
    for j in range(1, n_loci):
        if firsts[j] < firsts[j - 1]:
            loci_sorted = False
            break
    for edge in range(n_edges):
        s0 = callable_offsets[edge]
        s1 = callable_offsets[edge + 1]
        if s0 == s1:
            continue
        disjoint_sorted = loci_sorted
        if disjoint_sorted:
            if callable_spans[s0, 1] < callable_spans[s0, 0]:
                disjoint_sorted = False
            else:
                for sp in range(s0 + 1, s1):
                    if (
                        callable_spans[sp, 0] <= callable_spans[sp - 1, 1]
                        or callable_spans[sp, 1] < callable_spans[sp, 0]
                    ):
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
            for j in range(n_loci):
                f = firsts[j]
                l = lasts[j]
                for sp in range(s0, s1):
                    if callable_spans[sp, 0] <= f and callable_spans[sp, 1] >= l:
                        out[j, edge] = True
                        break
    return out


# The pairing statistic of every locus pair: each parent decidable at both loci contributes the term of its
# (k, n) count to three flip mixtures. A (k, n) count is coded n (n + 1) / 2 + k and its terms are tabulated once.
@kernel(overloads=_OVERLOADS["_pair_codes"], cache=True, nogil=True)
def _pair_codes(decidable, odd, parent_offsets, parent_edges, first, second, here, there, discordance):
    """Count codes per parent with edges decidable at both loci; returns the number of parents."""
    rows = 0
    for parent in range(len(parent_offsets) - 1):
        n = k_here = k_there = k_discordant = 0
        for slot in range(parent_offsets[parent], parent_offsets[parent + 1]):
            edge = parent_edges[slot]
            if decidable[first, edge] and decidable[second, edge]:
                n += 1
                k_here += odd[first, edge]
                k_there += odd[second, edge]
                if odd[first, edge] != odd[second, edge]:
                    k_discordant += 1
        if n:
            offset = n * (n + 1) // 2
            here[rows] = offset + k_here
            there[rows] = offset + k_there
            discordance[rows] = offset + k_discordant
            rows += 1
    return rows


@kernel(overloads=_OVERLOADS["_used_pair_codes"], cache=True, nogil=True)
def _used_pair_codes(decidable, odd, parent_offsets, parent_edges, codes):
    """Mark the switch (here/there) and discordance count codes that occur in any locus pair."""
    loci, parents = decidable.shape[0], len(parent_offsets) - 1
    switch, discordant = np.zeros(codes, dtype=np.bool_), np.zeros(codes, dtype=np.bool_)
    here, there = np.empty(parents, dtype=np.int64), np.empty(parents, dtype=np.int64)
    discordance = np.empty(parents, dtype=np.int64)
    for first in range(loci):
        for second in range(first + 1, loci):
            rows = _pair_codes(decidable, odd, parent_offsets, parent_edges, first, second, here, there, discordance)
            for row in range(rows):
                switch[here[row]] = True
                switch[there[row]] = True
                discordant[discordance[row]] = True
    return switch, discordant


@kernel(overloads=_OVERLOADS["_mixture_maximum"], cache=True, nogil=True)
def _mixture_maximum(table, rows, codes, count, sums):
    """Maximum over the grid of the parents' summed mixture terms (summed in parent order)."""
    sums[:] = 0.0
    for index in range(count):
        row = rows[codes[index]]
        for g in range(len(sums)):
            sums[g] += table[row, g]
    return np.max(sums)


@kernel(overloads=_OVERLOADS["_pairing_scores"], cache=True, nogil=True)
def _pairing_scores(
    decidable,
    odd,
    parent_offsets,
    parent_edges,
    switch_table,
    switch_rows,
    discordance_table,
    discordance_rows,
    positive_only,
):
    """Symmetric pairing log-LR of every locus pair; -inf where no parent is decidable at both loci.

    When ``positive_only`` is True, pairs whose exact lower bound on ``independent`` at probe switch-grid
    points already reaches ``paired`` (guaranteeing ``paired - independent <= 0``) skip the full 500-point
    independent scan and record ``0.0`` (preserving every strictly positive score bit-for-bit).
    """
    loci, parents = decidable.shape[0], len(parent_offsets) - 1
    scores = np.full((loci, loci), -np.inf)
    here, there = np.empty(parents, dtype=np.int64), np.empty(parents, dtype=np.int64)
    discordance = np.empty(parents, dtype=np.int64)
    n_switch = switch_table.shape[1]
    n_disc = discordance_table.shape[1]
    switch_sums = np.empty(n_switch)
    discordance_sums = np.empty(n_disc)
    probe_mid = 49 if n_switch > 49 else (n_switch - 1)
    probe_hi = n_switch - 1
    for first in range(loci):
        for second in range(first + 1, loci):
            rows = _pair_codes(decidable, odd, parent_offsets, parent_edges, first, second, here, there, discordance)
            if rows:
                paired = _mixture_maximum(discordance_table, discordance_rows, discordance, rows, discordance_sums)
                if positive_only and n_switch > 0:
                    # Exact lower-bound check: independent = max(L(here), L(there)) >= L(here, g), L(there, g)
                    # for every g in SWITCH_GRID, summed in identical parent order.
                    h0 = t0 = hm = tm = hh = th = 0.0
                    for idx in range(rows):
                        rh = switch_rows[here[idx]]
                        rt = switch_rows[there[idx]]
                        h0 += switch_table[rh, 0]
                        t0 += switch_table[rt, 0]
                        hm += switch_table[rh, probe_mid]
                        tm += switch_table[rt, probe_mid]
                        hh += switch_table[rh, probe_hi]
                        th += switch_table[rt, probe_hi]
                    if h0 >= paired or t0 >= paired or hm >= paired or tm >= paired or hh >= paired or th >= paired:
                        scores[first, second] = scores[second, first] = 0.0
                        continue
                independent = max(
                    _mixture_maximum(switch_table, switch_rows, here, rows, switch_sums),
                    _mixture_maximum(switch_table, switch_rows, there, rows, switch_sums),
                )
                scores[first, second] = scores[second, first] = paired - independent
    return scores


def _pairing_log_lr(loci, parents, *, parent_offsets=None, parent_edges=None, positive_only: bool = False):
    """Pairing statistic of every locus pair."""
    decidable = np.ascontiguousarray([locus["decidable"] for locus in loci], dtype=np.bool_)
    odd = np.ascontiguousarray([locus["odd"] for locus in loci], dtype=np.int64)
    if parent_offsets is None:
        parent_edges = np.argsort(parents, kind="stable")
        parent_offsets = np.r_[0, np.cumsum(np.unique(parents, return_counts=True)[1])].astype(np.int64)
    # Reorder columns once into parent-grouped order so _pair_codes streams contiguous memory.
    decidable_grouped = np.ascontiguousarray(decidable[:, parent_edges], dtype=np.bool_)
    odd_grouped = np.ascontiguousarray(odd[:, parent_edges], dtype=np.int64)
    seq_edges = np.arange(len(parent_edges), dtype=np.int64)
    largest = int(np.diff(parent_offsets).max())
    count_n = np.repeat(np.arange(largest + 1), np.arange(1, largest + 2))
    count_k = np.arange(len(count_n)) - count_n * (count_n + 1) // 2
    tables = []
    for used, grid in zip(
        _used_pair_codes(decidable_grouped, odd_grouped, parent_offsets, seq_edges, len(count_n)),
        (SWITCH_GRID, DISCORDANCE_GRID),
        strict=False,
    ):
        rows = np.full(len(count_n), -1, dtype=np.int64)
        rows[used] = np.arange(int(used.sum()))
        terms = mixture_terms(np.stack((count_k[used], count_n[used]), axis=1), grid)
        tables += [np.ascontiguousarray(terms.T), rows]
    return _pairing_scores(
        decidable_grouped, odd_grouped, parent_offsets, seq_edges, *tables, bool(positive_only)
    )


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
    members_of = sorted(
        (int(reported[index, 0]), int(reported[index, 1]), edge, index)
        for edge in range(edges)
        for index in range(crossover_offsets[edge], crossover_offsets[edge + 1])
    )
    groups: list[list[Any]] = []
    index: int | np.integer
    for lo, hi, edge, index in members_of:
        overlaps = bool(groups and lo <= groups[-1][1])
        if overlaps:
            groups[-1][1] = max(groups[-1][1], hi)
            groups[-1][2].append((edge, index))
        else:
            groups.append([lo, hi, [(edge, index)]])
    admitted: list[tuple[int, int, float, float, list[tuple[int, int]], int, NDArray[np.int64]]] = []
    for left, right, members in groups:
        parent_count = len({int(parents[edge]) for edge, _ in members})
        if parent_count < config.minimum_parents:
            continue
        decoded = np.asarray([crossovers[index, :2] for _, index in members])
        first, last = (
            float(cast(Callable[[], np.float64], decoded[:, 0].min)()),
            float(cast(Callable[[], np.float64], decoded[:, 1].max)()),
        )
        odd = np.zeros(edges, dtype=np.int64)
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
            mixture = mixture_terms(counts, SWITCH_GRID).sum(axis=1)
            below = mixture[SWITCH_GRID < ceiling]
            boundary = float(mixture_terms(counts, np.array([max(ceiling, float(SWITCH_GRID[0]))])).sum())
            bounded_max = max(float(below.max()), boundary) if below.size else boundary
            fraction_index = conv_argmax(mixture, reverse=rev)
            switch_fraction = float(odd_total / decidable_total)
            flip_adjusted = float(SWITCH_GRID[fraction_index])
            mixing_log_lr = max(float(mixture.max() - bounded_max), 0.0)
        nearest, distance = "", np.nan
        if bp_intervals:
            for start, end in bp_intervals:
                gap = max(int(start) - locus["right"], locus["left"] - int(end), 0)
                # The first nearest interval (the last under the reversal); distance starts as NaN.
                closer = (not gap > distance) if rev else (not gap >= distance)
                if closer:
                    nearest, distance = f"{start}-{end}", gap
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
                parents=";".join(parent_text),
                children=";".join(children_text),
                mixing_log_lr=mixing_log_lr,
                paired_locus="",
                paired_odd_meioses=0,
                pairing_log_lr=0.0,
                pairing_tests=0,
                nearest_supplied_breakpoint=nearest,
                breakpoint_distance_bp=float(distance),
            )
        )
    tests = len(loci) * (len(loci) - 1) // 2
    scores = (
        _pairing_log_lr(loci, parents, parent_offsets=parent_offsets, parent_edges=parent_edges, positive_only=True)
        if len(loci) > 1
        else None
    )
    for i, locus in enumerate(loci):
        # The best pairing is the first locus with the largest positive score (the last under the reversal).
        # Gate above floating-point summation drift so exact mathematical zeros never emit false pairings.
        j = -1 if scores is None else conv_argmax(scores[i], reverse=rev)
        positive = j >= 0 and cast(np.ndarray, scores)[i, j] > 1e-12
        if positive:
            other = loci[j]
            both = locus["decidable"] & other["decidable"]
            rows[i].update(
                paired_locus=rows[j]["locus"],
                paired_odd_meioses=int(((locus["odd"] == 1) & (other["odd"] == 1) & both).sum()),
                pairing_log_lr=float(cast(np.ndarray, scores)[i, j]),
            )
        rows[i]["pairing_tests"] = tests
    result = []
    min_switch = float(SWITCH_GRID[0])
    for row in rows:
        adjusted = row["pairing_log_lr"] - (math.log(row["pairing_tests"]) if row["pairing_tests"] else 0.0)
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
