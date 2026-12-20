"""Follow released meiosis chains and construct conditional recombination reports.

The chain supplies parity only; expected counts condition on released endpoints,
not the full read posterior. No exposure crosses a reset or excluded order zone.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import numpy as np

from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.pedigree import ParentEdges
from ...contracts.phase import PhasedSamples
from ...contracts.recombination import AppliedBreakpoints, Recombination, RecombinationSummary
from ...core.errors import InvariantError
from ...core.kernels import kernel, overload_table
from ...core.positions import insertion_indices
from . import junctions as junction_report
from .junctions import contig_breakpoints
from .map import (
    _EMPTY_F1,
    _MAP_DENSITY_FLOOR_PER_BP,
    _add_point,
    _project,
    _ro,
    aggregate_map,
    genetic_knots,
    map_bins,
)
from .parameters import RecombinationParameters

if TYPE_CHECKING:
    from numpy.typing import NDArray

    _Breakpoints = tuple[NDArray[np.int64], NDArray[np.int64], tuple[str, ...]]

# Peak RAM budget for expected + exposure float64 matrices in map_chromosome (AUDIT-05:160).
_POSTERIOR_MATRIX_BUDGET_BYTES = 256 << 20

_OVERLOADS = overload_table(
    {
        "_chain_bin_segments": "i64[1]:ro*2, i32[1]:ro",
        "_follow_and_posterior_all": (
            "i8[2]:ro, f32[2]:ro|f64[2]:ro, b[2]:ro, b[1]:ro, "
            "f64[1]:ro*3, i64[1]:ro, f64[1]:ro, f64, b, f64[1]:ro*2"
        ),
    }
)


def packed(rows, columns):
    """(offsets int64 [E+1], float64 [n, columns]) of per-edge row arrays."""
    offsets = np.r_[0, np.cumsum([len(item) for item in rows])].astype(np.int64)
    values = (
        np.concatenate([np.asarray(item, dtype=np.float64).reshape(-1, columns) for item in rows])
        if len(rows)
        else np.zeros((0, columns))
    )
    return offsets, values.reshape(-1, columns)


@kernel(overloads=_OVERLOADS["_chain_bin_segments"], cache=True, nogil=True)
def _chain_bin_segments(first, last, segments):
    """Assign each painting bin its unique non-negative segment id, or -1 if empty/mixed/excluded."""
    n_bins = len(first)
    out = np.full(n_bins, -1, dtype=np.int64)
    for b in range(n_bins):
        f = first[b]
        l = last[b]
        if l >= f:
            v = segments[f]
            if v >= 0:
                same = True
                for k in range(f + 1, l + 1):
                    if segments[k] != v:
                        same = False
                        break
                if same:
                    out[b] = v
    return out


def chain_bins(phase, segments, *, bin_edges=None):
    """(left, right, centre bp float64 [M], segment int64 [M], reset bool [M]) of the chain arrays' painting bins:
    each bin's half-open bp range and centre (family phase's bin_centers: the mean position of its sites, which the
    meiosis transitions use), the segment of its sites on the decoded axis ``segments`` (-1 when its sites fall in
    two segments or in an excluded breakpoint zone), and where a new segment starts."""
    edges = (
        [phase.component_bin_edges(c) for c in range(len(phase.bin_edge_offsets) - 1)]
        if bin_edges is None
        else bin_edges
    )
    left_i = np.concatenate([e[:-1] for e in edges]).astype(np.int64) if edges else np.zeros(0, dtype=np.int64)
    right_i = np.concatenate([e[1:] for e in edges]).astype(np.int64) if edges else np.zeros(0, dtype=np.int64)
    positions = np.asarray(phase.positions, dtype=np.int64)
    first = insertion_indices(positions, left_i)
    last = insertion_indices(positions, right_i) - 1
    segment = _chain_bin_segments(
        _ro(first, np.int64),
        _ro(last, np.int64),
        _ro(segments, np.int32),
    )
    reset = np.ones(len(left_i), dtype=bool)
    reset[1:] = segment[1:] != segment[:-1]
    return (
        left_i.astype(np.float64),
        right_i.astype(np.float64),
        np.asarray(phase.bin_centers, dtype=np.float64),
        segment,
        reset,
    )


def follow_chain(source, support, reset, left, right, centres, segment):
    """One meiosis from its chain arrays: (called events (n, 5): left bp, right bp, released-homologue support left
    and right, segment; reported intervals (n, 2), inclusive bp; callable spans (m, 3); marker counts (released bins,
    bins of followed stretches, of them without a released homologue); the map markers for
    map.posterior_intervals: the released bins, whether each starts a stretch, and the released parity of the
    interval ending at each)."""
    released = (source >= 0) & (segment >= 0)
    stretch = np.cumsum(reset)
    events, reported, spans = [], [], []
    followed = np.zeros(len(source), dtype=bool)
    previous = -1
    for b in np.flatnonzero(released):
        if previous >= 0 and stretch[b] == stretch[previous]:
            followed[previous : b + 1] = True
            part = float(segment[b])
            merge = bool(spans and spans[-1][1] == centres[previous] and spans[-1][2] == part)
            if merge:
                spans[-1] = (spans[-1][0], float(centres[b]), part)
            else:
                spans.append((float(centres[previous]), float(centres[b]), part))
            changed = source[b] != source[previous]
            if changed:
                events.append(
                    (float(centres[previous]), float(centres[b]), float(support[previous]), float(support[b]), part)
                )
                reported.append((int(left[previous]), int(right[b]) - 1))
        previous = b
    counts = (int(released.sum()), int(followed.sum()), int(np.sum(followed & ~released)))
    markers = np.flatnonzero(released)
    marker_reset = np.ones(len(markers), dtype=bool)
    marker_reset[1:] = stretch[markers[1:]] != stretch[markers[:-1]]
    parity = np.zeros(len(markers), dtype=np.float64)
    parity[1:] = source[markers[1:]] != source[markers[:-1]]
    result = (
        np.asarray(events, dtype=np.float64).reshape(-1, 5),
        np.asarray(reported, dtype=np.int64).reshape(-1, 2),
        np.asarray(spans, dtype=np.float64).reshape(-1, 3),
        counts,
        (markers, marker_reset, parity),
    )

    return result


@kernel(overloads=_OVERLOADS["_follow_and_posterior_all"], cache=True, nogil=True)
def _follow_and_posterior_all(
    chain_source,
    chain_support,
    chain_reset,
    segment_reset,
    left,
    right,
    centres,
    segment,
    bins,
    rate,
    has_map,
    centre_genetic,
    bin_genetic,
):
    """Fused two-pass follow_chain + posterior_intervals + packed across all edges.

    Pass 1 counts per-edge crossovers, callable spans, marker_counts and accumulates expected/exposure
    using a monotonic bin pointer with a single-bin fast path (scientifically identical to calling
    follow_chain + posterior_intervals + packed per edge). Pass 2 fills exact-sized packed tables.
    """
    n_edges, n_bins_chain = chain_source.shape
    n_map_bins = len(bins) - 1
    expected = np.zeros((n_edges, n_map_bins), dtype=np.float64)
    exposure = np.zeros((n_edges, n_map_bins), dtype=np.float64)
    marker_counts = np.zeros((n_edges, 3), dtype=np.int64)
    co_counts = np.zeros(n_edges, dtype=np.int64)
    sp_counts = np.zeros(n_edges, dtype=np.int64)

    for edge in range(n_edges):
        stretch = 0
        prev_b = -1
        prev_stretch = -1
        prev_source = -1
        in_span = False
        n_rel = 0
        n_inside = 0
        n_unres = 0
        bin_idx = 0
        for b in range(n_bins_chain):
            if chain_reset[edge, b] or segment_reset[b]:
                stretch += 1
            src = chain_source[edge, b]
            seg = segment[b]
            if src >= 0 and seg >= 0:
                n_rel += 1
                if prev_b >= 0 and stretch == prev_stretch:
                    if not in_span:
                        sp_counts[edge] += 1
                        n_inside += 1
                        in_span = True
                    n_inside += b - prev_b
                    n_unres += b - prev_b - 1
                    changed = src != prev_source
                    if changed:
                        co_counts[edge] += 1
                    l_pos = centres[prev_b]
                    r_pos = centres[b]
                    dist = r_pos - l_pos
                    if dist <= 0.0:
                        if changed and n_map_bins > 0:
                            _add_point(bins, expected[edge], l_pos, 1.0)
                    else:
                        lam = (centre_genetic[b] - centre_genetic[prev_b]) if has_map else (rate * dist)
                        tangent = math.tanh(lam)
                        odd_mean = lam / tangent if lam > 0.0 else 1.0
                        exp_val = odd_mean if changed else (lam * tangent)
                        if n_map_bins > 0:
                            if bin_idx > 0 and bins[bin_idx] > l_pos:
                                bin_idx = max(0, np.searchsorted(bins, l_pos, side="right") - 1)
                            while bin_idx + 1 < n_map_bins and bins[bin_idx + 1] <= l_pos:
                                bin_idx += 1
                            if bins[bin_idx] <= l_pos and r_pos <= bins[bin_idx + 1]:
                                expected[edge, bin_idx] += exp_val
                                exposure[edge, bin_idx] += dist
                            else:
                                idx = bin_idx
                                if not has_map:
                                    dens = exp_val / dist
                                    while idx < n_map_bins and bins[idx] < r_pos:
                                        a = l_pos if l_pos > bins[idx] else bins[idx]
                                        c = r_pos if r_pos < bins[idx + 1] else bins[idx + 1]
                                        if c > a:
                                            expected[edge, idx] += dens * (c - a)
                                            exposure[edge, idx] += c - a
                                        idx += 1
                                else:
                                    eff_lam = lam + _MAP_DENSITY_FLOOR_PER_BP * dist
                                    inv_eff = exp_val / eff_lam
                                    while idx < n_map_bins and bins[idx] < r_pos:
                                        a = l_pos if l_pos > bins[idx] else bins[idx]
                                        c = r_pos if r_pos < bins[idx + 1] else bins[idx + 1]
                                        if c > a:
                                            ma = centre_genetic[prev_b] if a == l_pos else bin_genetic[idx]
                                            mc = centre_genetic[b] if c == r_pos else bin_genetic[idx + 1]
                                            expected[edge, idx] += inv_eff * (
                                                (mc - ma) + _MAP_DENSITY_FLOOR_PER_BP * (c - a)
                                            )
                                            exposure[edge, idx] += c - a
                                        idx += 1
                else:
                    in_span = False
                prev_b = b
                prev_stretch = stretch
                prev_source = src
        marker_counts[edge, 0] = n_rel
        marker_counts[edge, 1] = n_inside
        marker_counts[edge, 2] = n_unres

    co_offsets = np.zeros(n_edges + 1, dtype=np.int64)
    sp_offsets = np.zeros(n_edges + 1, dtype=np.int64)
    for edge in range(n_edges):
        co_offsets[edge + 1] = co_offsets[edge] + co_counts[edge]
        sp_offsets[edge + 1] = sp_offsets[edge] + sp_counts[edge]

    co_rows = np.empty((co_offsets[n_edges], 5), dtype=np.float64)
    rep_rows = np.empty((co_offsets[n_edges], 2), dtype=np.int64)
    sp_rows = np.empty((sp_offsets[n_edges], 3), dtype=np.float64)

    for edge in range(n_edges):
        stretch = 0
        prev_b = -1
        prev_stretch = -1
        prev_source = -1
        co_i = co_offsets[edge]
        sp_i = sp_offsets[edge]
        has_open_span = False
        for b in range(n_bins_chain):
            if chain_reset[edge, b] or segment_reset[b]:
                stretch += 1
            src = chain_source[edge, b]
            seg = segment[b]
            if src >= 0 and seg >= 0:
                if prev_b >= 0 and stretch == prev_stretch:
                    if has_open_span:
                        sp_rows[sp_i - 1, 1] = centres[b]
                    else:
                        sp_rows[sp_i, 0] = centres[prev_b]
                        sp_rows[sp_i, 1] = centres[b]
                        sp_rows[sp_i, 2] = float(seg)
                        sp_i += 1
                        has_open_span = True
                    if src != prev_source:
                        co_rows[co_i, 0] = centres[prev_b]
                        co_rows[co_i, 1] = centres[b]
                        co_rows[co_i, 2] = float(chain_support[edge, prev_b])
                        co_rows[co_i, 3] = float(chain_support[edge, b])
                        co_rows[co_i, 4] = float(seg)
                        rep_rows[co_i, 0] = np.int64(left[prev_b])
                        rep_rows[co_i, 1] = np.int64(right[b]) - 1
                        co_i += 1
                else:
                    has_open_span = False
                prev_b = b
                prev_stretch = stretch
                prev_source = src

    return co_offsets, co_rows, rep_rows, sp_offsets, sp_rows, marker_counts, expected, exposure


def map_chromosome(
    phase: PhasedSamples,
    edges: ParentEdges,
    config: RecombinationParameters,
    chromosome_map: ChromosomeGeneticMap,
    *,
    reverse: bool = False,
) -> Recombination:
    """Recombination of one chromosome from its released meiosis chains.

    ``phase`` PhasedSamples with meiosis chains; ``edges`` ParentEdges (the edges the phase was
    conditioned on, whose order the chain rows follow).
    """
    if phase.edges_identity != edges.identity:
        raise InvariantError(f"{phase.contig}: family phase was conditioned on a different pedigree")
    if phase.chain_source is None:
        raise InvariantError(
            f"{phase.contig}: the family-phase product carries no meiosis chains; recompute family phase"
        )
    names = phase.sample_ids
    positions = np.asarray(phase.positions, dtype=np.int64)
    components = np.asarray(phase.component_ids, dtype=np.int32)
    bin_edges = tuple(phase.component_bin_edges(c) for c in range(len(phase.bin_edge_offsets) - 1))
    breakpoints = contig_breakpoints(config.order_breakpoints, phase.contig)
    if breakpoints is None:
        segments, origin, masked = components, None, 0
    else:
        segments, origin, masked = junction_report.split_at_breakpoints(
            positions, components, breakpoints, bin_edges
        )
    parents, children, slots = (np.asarray(x, dtype=np.int64) for x in (edges.parents, edges.children, edges.slots))
    left, right, centres, segment, segment_reset = chain_bins(phase, segments, bin_edges=bin_edges)
    if len(positions):
        bins = map_bins(positions, segments, config.bin_bp)
        knots, knot_genetic = genetic_knots(positions, chromosome_map)
    else:
        bins = np.zeros(1, dtype=np.float64)
        knots, knot_genetic = None, None
    has_map = knots is not None
    centre_genetic = _project(knots, centres, knot_genetic) if has_map else _EMPTY_F1
    rate = float(chromosome_map.fallback_rate_per_bp)
    support_arr = np.asarray(phase.chain_support)
    support_dtype = np.float32 if support_arr.dtype == np.float32 else np.float64
    n_edges = int(phase.chain_source.shape[0])
    n_map_bins = max(0, len(bins) - 1)
    source_ro = _ro(phase.chain_source, np.int8)
    support_ro = _ro(support_arr, support_dtype)
    reset_ro = _ro(phase.chain_reset, np.bool_)
    seg_reset_ro = _ro(segment_reset, np.bool_)
    left_ro = _ro(left, np.float64)
    right_ro = _ro(right, np.float64)
    centres_ro = _ro(centres, np.float64)
    segment_ro = _ro(segment, np.int64)
    bins_ro = _ro(bins, np.float64)
    cg_ro = _ro(centre_genetic, np.float64) if has_map else _EMPTY_F1
    bg_ro = _ro(_project(knots, bins, knot_genetic), np.float64) if has_map else _EMPTY_F1
    if n_edges > 0 and n_map_bins > 0 and 16 * n_edges * n_map_bins > _POSTERIOR_MATRIX_BUDGET_BYTES:
        # Chunk over edges so expected + exposure stay <= 256 MiB instead of O(E * B_map) (AUDIT-05:160).
        # Full (B_map,) bin totals feed aggregate_map; Recombination stores (E, 1) per-edge sums, preserving
        # exact per-edge totals, RecombinationMap, summary, and exposure/expected shape equality.
        per_edge_bytes = 16 * n_map_bins
        edge_batch = max(1, (_POSTERIOR_MATRIX_BUDGET_BYTES - per_edge_bytes) // per_edge_bytes)
        crossover_offsets = np.empty(n_edges + 1, dtype=np.int64)
        crossover_offsets[0] = 0
        callable_offsets = np.empty(n_edges + 1, dtype=np.int64)
        callable_offsets[0] = 0
        marker_counts = np.empty((n_edges, 3), dtype=np.int64)
        expected_total = np.zeros(n_map_bins, dtype=np.float64)
        exposure_total = np.zeros(n_map_bins, dtype=np.float64)
        expected = np.empty((n_edges, 1), dtype=np.float64)
        exposure = np.empty((n_edges, 1), dtype=np.float64)
        co_parts: list[np.ndarray] = []
        rep_parts: list[np.ndarray] = []
        sp_parts: list[np.ndarray] = []
        co_base = 0
        sp_base = 0
        for e0 in range(0, n_edges, edge_batch):
            e1 = min(e0 + edge_batch, n_edges)
            c_co_off, c_co, c_rep, c_sp_off, c_sp, c_mc, c_exp, c_exu = _follow_and_posterior_all(
                source_ro[e0:e1],
                support_ro[e0:e1],
                reset_ro[e0:e1],
                seg_reset_ro,
                left_ro,
                right_ro,
                centres_ro,
                segment_ro,
                bins_ro,
                rate,
                has_map,
                cg_ro,
                bg_ro,
            )
            crossover_offsets[e0 + 1 : e1 + 1] = c_co_off[1:] + co_base
            callable_offsets[e0 + 1 : e1 + 1] = c_sp_off[1:] + sp_base
            co_base = int(crossover_offsets[e1])
            sp_base = int(callable_offsets[e1])
            if len(c_co):
                co_parts.append(c_co)
                rep_parts.append(c_rep)
            if len(c_sp):
                sp_parts.append(c_sp)
            marker_counts[e0:e1] = c_mc
            expected_total += c_exp.sum(axis=0)
            exposure_total += c_exu.sum(axis=0)
            expected[e0:e1, 0] = c_exp.sum(axis=1)
            exposure[e0:e1, 0] = c_exu.sum(axis=1)
            del c_exp, c_exu
        crossover_rows = np.concatenate(co_parts) if co_parts else np.empty((0, 5), dtype=np.float64)
        reported_rows = np.concatenate(rep_parts) if rep_parts else np.empty((0, 2), dtype=np.int64)
        callable_rows = np.concatenate(sp_parts) if sp_parts else np.empty((0, 3), dtype=np.float64)
        map_expected = expected_total[None, :]
        map_exposure = exposure_total[None, :]
    else:
        (
            crossover_offsets,
            crossover_rows,
            reported_rows,
            callable_offsets,
            callable_rows,
            marker_counts,
            expected,
            exposure,
        ) = _follow_and_posterior_all(
            source_ro,
            support_ro,
            reset_ro,
            seg_reset_ro,
            left_ro,
            right_ro,
            centres_ro,
            segment_ro,
            bins_ro,
            rate,
            has_map,
            cg_ro,
            bg_ro,
        )
        map_expected = expected
        map_exposure = exposure
        # Canonical (n_edges, 1) per-edge totals whenever map bins exist so crossing
        # _POSTERIOR_MATRIX_BUDGET_BYTES is strictly an internal RAM-chunking detail (D10-37).
        if n_map_bins > 0:
            expected = expected.sum(axis=1, keepdims=True)
            exposure = exposure.sum(axis=1, keepdims=True)
    curve = aggregate_map(bins, crossover_rows, callable_rows, map_expected, map_exposure, knots, knot_genetic)
    applied = None
    if origin is not None:
        # Calls and spans were followed per segment; report assembly components again.
        for rows, column in ((crossover_rows, 4), (callable_rows, 2)):
            if len(rows):
                rows[:, column] = origin[rows[:, column].astype(np.int64)]
        applied = AppliedBreakpoints(
            cast("_Breakpoints", breakpoints)[0],
            cast("_Breakpoints", breakpoints)[1],
            cast("_Breakpoints", breakpoints)[2],
            masked,
            origin,
        )
    reversed_calls = junction_report.in_reversed_segment(crossover_rows, breakpoints)
    loci = junction_report.detect_junctions(
        phase.contig,
        names,
        parents,
        children,
        crossover_rows,
        crossover_offsets,
        reported_rows,
        callable_rows,
        callable_offsets,
        config.junctions,
        chromosome_map,
        breakpoints,
        reverse=reverse,
    )
    summary = RecombinationSummary(
        phase.contig,
        len(parents),
        int(np.count_nonzero(np.diff(callable_offsets))),
        len(crossover_rows),
        float(curve.expected_crossovers.sum()),
        int(marker_counts[:, 2].sum()),
        float(curve.exposure_meiosis_bp.sum()),
        float(curve.covered_bp.sum()),
        float(curve.cumulative_observed_cM[-1]) if len(curve.cumulative_observed_cM) else 0.0,
        int(np.sum(curve.exposure_meiosis_bp == 0)),
        0 if breakpoints is None else len(breakpoints[0]) + len(breakpoints[1]),
        masked,
        len(loci),
        sum(locus.flagged for locus in loci),
        bool(phase.diagnostics.converged),
    )
    return Recombination(
        contig=phase.contig,
        sample_ids=names,
        edge_parent=parents,
        edge_child=children,
        edge_slot=slots,
        crossover_offsets=crossover_offsets,
        crossovers=crossover_rows,
        reported_intervals=reported_rows,
        in_reversed_segment=reversed_calls,
        callable_offsets=callable_offsets,
        callable_spans=callable_rows,
        marker_counts=marker_counts,
        expected_crossovers=expected,
        exposure=exposure,
        map=curve,
        junctions=loci,
        order_breakpoints=applied,
        summary=summary,
    )
