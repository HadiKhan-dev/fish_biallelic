"""OUTPUT/painting/: read-only founder callability, carrier support, assembly-search, founder-count
and sample-switch tables of one painted chromosome.

  founder_support.csv          per component and founder row: called/missing alleles, observed named carriers
                               (samples whose released painting names the row at a site with read depth),
                               pooled candidates (tracks the reads cannot separate between identical rows)
  founder_support_windows.csv  the same per 200-site window
  assembly_search.csv          every record of the final assembly's join searches (level, span, record fields)
  assembly_search_shadow_alternatives.csv  ordered shadow alternatives keyed by contig and assembly_search_row
  assembly_search_items.csv    unbudgeted symmetric/plateau collection items with parent, column and ordinal
  founder_counts.csv           per component: how firmly its founder count is determined (final count step;
                               count cycles and band-straddling decisions of the final and feedback join searches)
  sample_switches.csv          painted switches per sample relative to the cohort median
  label_continuity.csv         every accepted label-continuity move with its winners' switch directions and
                               whether the founder identity across its link is identified
  sample_segments.csv          the released painting per sample: runs of bins with one release (status, named
                               founder row, candidate rows), switch intervals included
  painting_model.csv           per component: the estimated copying model (reset rate per Morgan, panel-error
                               share and mean run length in bp, the emission and path divisors)

Carrier support uses released named painting tracks intersected with positive read depth: it is
painting-dependent, not independent lineage evidence or a phasing probability, and samples are correlated.
Unknown/pooled ancestry does not count as a named carrier. Labels are component-local. Diagnostics only: nothing
here is filtered, reweighted or fed back.
"""

from __future__ import annotations

import json
from bisect import bisect_left, bisect_right
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ...results.reader import Results

import numpy as np

from ...contracts.painting import segment_rows
from ...core.errors import InvariantError
from ...core.kernels import kernel
from .tables import contig_part, reuse_names, table_filename, write_contig_tables

WINDOW_SITES = 200
SUPPORT_BASIS = "released named painting ancestry AND positive depth; correlated samples"
TABLES = ("founder_support", "founder_support_windows", "assembly_search", "sample_switches", "founder_counts")
PAINTING_TABLES = (
    "founder_support",
    "founder_support_windows",
    "assembly_search",
    "sample_switches",
    "founder_counts",
    "assembly_search_shadow_alternatives",
    "assembly_search_items",
    "sample_segments",
    "label_continuity",
    "painting_model",
)


def _single_identity(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping) and value:
        values = set(value.values())
        if len(values) == 1:
            return next(iter(values))
    return None


# ------------------------------------------------------------------------------------- assembly searches
class _SearchOverlapIndex:
    """O((S + Q) log S) interval-overlap accumulator for join-search count/cycle summaries (L-29)."""

    def __init__(self, searches) -> None:
        self._raw = searches
        items = []
        valid = True
        tot_c = tot_u = tot_a = 0
        for _, start, end, summary in searches:
            s_i, e_i = int(start), int(end)
            if s_i > e_i:
                valid = False
                break
            c_i = int(summary.count.cycles)
            u_i = int(summary.count.cycles_undecided)
            a_i = int(summary.ambiguous_count_calls)
            items.append((s_i, e_i, c_i, u_i, a_i))
            tot_c += c_i
            tot_u += u_i
            tot_a += a_i
        self._valid = valid
        self._total = (len(items), tot_c, tot_u, tot_a)
        if not valid or not items:
            self._end_keys: list[int] = []
            self._end_pref: list[tuple[int, int, int]] = [(0, 0, 0)]
            self._start_keys: list[int] = []
            self._start_pref: list[tuple[int, int, int]] = [(0, 0, 0)]
            return
        by_end = sorted(items, key=lambda x: x[1])
        self._end_keys = [x[1] for x in by_end]
        end_pref = [(0, 0, 0)]
        sc = su = sa = 0
        for _, _, c_i, u_i, a_i in by_end:
            sc += c_i
            su += u_i
            sa += a_i
            end_pref.append((sc, su, sa))
        self._end_pref = end_pref

        by_start = sorted(items, key=lambda x: x[0])
        self._start_keys = [x[0] for x in by_start]
        start_pref = [(0, 0, 0)]
        sc = su = sa = 0
        for _, _, c_i, u_i, a_i in by_start:
            sc += c_i
            su += u_i
            sa += a_i
            start_pref.append((sc, su, sa))
        self._start_pref = start_pref

    def query(self, first: int, last: int):
        if not self._valid or first > last:
            return _count_calls(self._raw, first, last)
        tot_n, tot_c, tot_u, tot_a = self._total
        if tot_n == 0:
            return (None, None, None)
        # Disjoint intervals: end < first (before) and start > last (after).
        n_before = bisect_left(self._end_keys, first)
        n_le_last = bisect_right(self._start_keys, last)
        if n_le_last - n_before <= 0:
            return (None, None, None)
        bc, bu, ba = self._end_pref[n_before]
        lc, lu, la = self._start_pref[n_le_last]
        return (lc - bc, lu - bu, la - ba)


@kernel(
    overloads=(
        "b[2]:?, i64[1], b[2], b[1]:?, i64[1], i32[3]:?, i32[1], i64[1], i32[1], "
        "i32[2], i32[2], b[2], b[2]"
    ),
    cache=True,
    nogil=True,
)
def _accumulate_support(
    observed,
    site_index,
    called_mask,
    eligible,
    bins,
    member_ids,
    single_named,
    pool_offsets,
    pool_rows,
    support,
    pooled,
    carriers,
    candidates,
):
    """Accumulate named (<=2 tracks) and CSR-pooled founder support without O(N L K) or [U, K] LUTs (L-30, K-02)."""
    n_samples = observed.shape[0]
    n_sites = site_index.shape[0]
    k_founders = called_mask.shape[0]
    n_bins = member_ids.shape[2]
    seen = np.zeros(k_founders, dtype=np.int64)
    bin_pool = np.empty(k_founders, dtype=np.int32)
    stamp = np.int64(0)
    for sample in range(n_samples):
        if not eligible[sample]:
            continue
        prev_b = np.int64(-1)
        f0 = np.int32(-1)
        f1 = np.int32(-1)
        pool_len = np.int64(0)
        for s in range(n_sites):
            if not observed[sample, site_index[s]]:
                continue
            b = bins[s]
            if b < 0 or b >= n_bins:
                continue
            if b != prev_b:
                prev_b = b
                m0 = member_ids[sample, 0, b]
                m1 = member_ids[sample, 1, b]
                f0 = single_named[m0]
                f1 = single_named[m1]
                p0_lo = pool_offsets[m0]
                p0_hi = pool_offsets[m0 + 1]
                p1_lo = pool_offsets[m1]
                p1_hi = pool_offsets[m1 + 1]
                pool_len = np.int64(0)
                if p0_lo < p0_hi or p1_lo < p1_hi:
                    stamp += 1
                    for t in range(p0_lo, p0_hi):
                        r = pool_rows[t]
                        if seen[r] != stamp:
                            seen[r] = stamp
                            bin_pool[pool_len] = r
                            pool_len += 1
                    for t in range(p1_lo, p1_hi):
                        r = pool_rows[t]
                        if seen[r] != stamp:
                            seen[r] = stamp
                            bin_pool[pool_len] = r
                            pool_len += 1
            if f0 >= 0 and called_mask[f0, s]:
                support[f0, s] += 1
                carriers[f0, sample] = True
            if f1 >= 0 and f1 != f0 and called_mask[f1, s]:
                support[f1, s] += 1
                carriers[f1, sample] = True
            for t in range(pool_len):
                r = bin_pool[t]
                if called_mask[r, s]:
                    pooled[r, s] += 1
                    candidates[r, sample] = True


def _count_calls(searches, first: int, last: int):
    """(count cycles, undecided cycles, band-straddling count decisions) of the join searches overlapping
    [first, last]; (None, None, None) when no join search covers the span. Each search counts once,
    even when a pass-through component lists that search at several levels."""
    cycles = undecided = ambiguous = 0
    recorded = False
    for _, start, end, summary in searches:
        if end < first or start > last:
            continue
        recorded = True
        cycles += summary.count.cycles
        undecided += summary.count.cycles_undecided
        ambiguous += summary.ambiguous_count_calls
    return (cycles, undecided, ambiguous) if recorded else (None, None, None)


def _fast_json_item(item: Any, dumps=json.dumps) -> str:
    """Fast sorted-key JSON serialization matching ``json.dumps(item, sort_keys=True)`` for common scalars."""
    t = type(item)
    if t is int:
        return str(item)
    if item is None:
        return "null"
    if t is bool:
        return "true" if item else "false"
    return dumps(item, sort_keys=True)


def assembly_search_tables(
    rows,
    *,
    need_parents: bool = True,
    need_alternatives: bool = True,
    need_items: bool = True,
):
    """Separate alternatives without changing records or the other event fields.

    A span/level can occur more than once, so the contig-local row ordinal is the
    join key. The alternative ordinal preserves list order. Each value is one
    original dict, including absent keys and JSON nulls; batch_size, K and the
    shadow_combinations budget bound its internal arrays (see the output guide).
    """
    parents, alternatives, items = [], [], []
    if not need_parents and not need_alternatives and not need_items:
        return parents, alternatives, items
    dumps = json.dumps
    fast_json = _fast_json_item
    alt_append = alternatives.append
    item_extend = items.extend
    parent_append = parents.append
    id_json_cache: dict[int, tuple[Any, str]] = {}
    for index, original in enumerate(rows):
        row = None
        if need_parents:
            level = original["Level"]
            first_v = original["FirstVariant1Based"]
            last_v = original["LastVariant1Based"]
            row = {
                "Level": level,
                "FirstVariant1Based": first_v,
                "LastVariant1Based": last_v,
                "assembly_search_row": index,
            }
            row.update(original)
        if need_parents or need_alternatives:
            values = original.get("shadow_alternatives")
            if values is not None:
                if row is not None:
                    row["shadow_alternatives"] = len(values)
                if need_alternatives:
                    level = original["Level"]
                    first_v = original["FirstVariant1Based"]
                    last_v = original["LastVariant1Based"]
                    for alternative, value in enumerate(values):
                        alt_append(
                            {
                                "assembly_search_row": index,
                                "Level": level,
                                "FirstVariant1Based": first_v,
                                "LastVariant1Based": last_v,
                                "alternative": alternative,
                                "value": value,
                            }
                        )
        if need_parents or need_items:
            for column in SEARCH_COLLECTION_FIELDS:
                value = original.get(column)
                if isinstance(value, (list, tuple)):
                    # observed_panels is a scalar census in some events and a list
                    # in others. The fixed-size descriptor keeps that distinction,
                    # including for an empty list with no item rows.
                    if row is not None:
                        row[column] = {"items": len(value)}
                    if not need_items or not value:
                        continue
                    emitted = []
                    emit_append = emitted.append
                    for i, item in enumerate(value):
                        t = type(item)
                        if t is int:
                            encoded = str(item)
                        elif item is None:
                            encoded = "null"
                        elif t is bool:
                            encoded = "true" if item else "false"
                        else:
                            obj_id = id(item)
                            cached = id_json_cache.get(obj_id)
                            if cached is not None and cached[0] is item:
                                encoded = cached[1]
                            else:
                                encoded = fast_json(item, dumps)
                                if len(id_json_cache) < 4096:
                                    id_json_cache[obj_id] = (item, encoded)
                        emit_append(
                            {
                                "assembly_search_row": index,
                                "column": column,
                                "item": i,
                                "value": encoded,
                            }
                        )
                    item_extend(emitted)
        if row is not None:
            parent_append(row)
    return parents, alternatives, items


# Symmetric/plateau families retain all observed alternatives, not just the
# bounded number of executed continuations. They have no cardinality budget.
SEARCH_COLLECTION_FIELDS = (
    "panels",
    "alternatives",
    "observed_panels",
    "replay_panels",
    "cycle_excluded_panels",
    "values",
    "minimum_switches",
    "source_passes",
)

SEARCH_ITEM_COLUMNS = ("assembly_search_row", "column", "item", "value")
"""Columns in published order.

    assembly_search_row: zero-based parent assembly-search row within the contig (1).
    column: original collection column name (text).
    item: zero-based position within the original collection (1).
    value: one original alternative, panel, score or source as JSON; panel shape at most K by batch_size (text).
"""


SHADOW_ALTERNATIVE_COLUMNS = (
    "assembly_search_row",
    "Level",
    "FirstVariant1Based",
    "LastVariant1Based",
    "alternative",
    "value",
)
"""Columns in published order.

    assembly_search_row: zero-based parent row within the contig's assembly_search table (1).
    Level: parent's assembly level (1).
    FirstVariant1Based: parent's first variant coordinate, inclusive (bp).
    LastVariant1Based: parent's last variant coordinate, inclusive (bp).
    alternative: zero-based index in the original shadow_alternatives list (1).
    value: original alternative dictionary as sorted-key JSON; bounded by batch size, K and shadow_combinations (text).
"""


# ------------------------------------------------------------------------------------- tables
def _support_statistics(called, named, pooled, *, carriers=None, candidates=None):
    """Shared support columns, with whole-founder sample counts in published column order."""
    values, pooled_values = named[called], pooled[called]
    result = dict(CalledAlleles=int(called.sum()), MissingAlleles=int((~called).sum()))
    if carriers is not None:
        result["ObservedCarrierSamples"] = int(carriers.sum())
    result["CalledSitesWithoutObservedNamedCarrier"] = int(np.sum(values == 0))
    if carriers is not None:
        result["MinimumObservedCarriers"] = None if not len(values) else int(values.min())
    result["MeanObservedCarriers"] = None if not len(values) else float(values.mean())
    if candidates is not None:
        result["ObservedPooledCandidateSamples"] = int(candidates.sum())
    result["MeanObservedPooledCandidates"] = None if not len(values) else float(pooled_values.mean())
    result["CalledSitesWithoutObservedNamedOrPooledCandidate"] = int(np.sum(values + pooled_values == 0))
    return result


def founder_support_tables(painting, sites, observed, searches, *, window_sites=WINDOW_SITES):
    """(founder_support, founder_support_windows, assembly_search) row lists of one chromosome.

    ``painting``: ChromosomePainting with panels; ``sites``/``observed``: the evidence positions and its
    positive-depth mask bool [N, L]; ``searches``: the final assembly's join searches.
    """
    sites = np.asarray(sites)
    observed = np.ascontiguousarray(observed, dtype=np.bool_)
    samples = len(painting.sample_ids)
    if observed.shape != (samples, len(sites)):
        raise InvariantError("founder support and observation axes do not match")
    summaries, windows = [], []
    for component_index, component in enumerate(painting.components):
        panel = component.panel
        positions = np.asarray(panel.positions)
        index = np.searchsorted(sites, positions)
        if np.any(index >= len(sites)) or not np.array_equal(sites[index], positions):
            raise InvariantError("founder support and observation axes do not match")
        calls = np.asarray(panel.released)
        k_founders, n_sites = calls.shape
        # One count per sample/site, even if both homologues have this label (or this candidate row).
        support = np.zeros(calls.shape, dtype=np.int32)
        pooled = np.zeros(calls.shape, dtype=np.int32)
        carriers = np.zeros((k_founders, samples), dtype=bool)
        candidates = np.zeros_like(carriers)
        called_mask = calls >= 0
        if hasattr(component, "bins") and hasattr(component, "member_ids") and hasattr(component, "member_sets"):
            n_bins = component.bins.n_bins
            if n_bins > 0 and n_sites > 0 and k_founders > 0:
                bins = np.ascontiguousarray(np.searchsorted(component.bins.edges, positions, side="right") - 1, dtype=np.int64)
                n_sets = len(component.member_sets)
                single_named = np.full(n_sets, -1, dtype=np.int32)
                pool_offsets = np.empty(n_sets + 1, dtype=np.int64)
                pool_offsets[0] = 0
                total_pool = 0
                for mid, rows in enumerate(component.member_sets):
                    if len(rows) == 1:
                        single_named[mid] = int(rows[0])
                    elif len(rows) >= 2:
                        total_pool += len(rows)
                    pool_offsets[mid + 1] = total_pool
                pool_rows = np.empty(total_pool, dtype=np.int32)
                if total_pool:
                    cursor = 0
                    for rows in component.member_sets:
                        if len(rows) >= 2:
                            end_c = cursor + len(rows)
                            pool_rows[cursor:end_c] = rows
                            cursor = end_c
                _accumulate_support(
                    observed,
                    np.ascontiguousarray(index, dtype=np.int64),
                    np.ascontiguousarray(called_mask, dtype=np.bool_),
                    np.ascontiguousarray(component.eligible, dtype=np.bool_),
                    bins,
                    np.ascontiguousarray(component.member_ids, dtype=np.int32),
                    single_named,
                    pool_offsets,
                    pool_rows,
                    support,
                    pooled,
                    carriers,
                    candidates,
                )
        else:
            for sample in range(samples):
                for chunk in component.chunks(sample):
                    lo, hi = np.searchsorted(positions, [chunk.start, chunk.end])
                    depth = observed[sample, index[lo:hi]]
                    named = {rows[0] for rows in chunk.members if len(rows) == 1}
                    pooled_rows = {row for rows in chunk.members if len(rows) >= 2 for row in rows}
                    for rows, counts, flags in ((named, support, carriers), (pooled_rows, pooled, candidates)):
                        for founder in rows:
                            usable = depth & called_mask[founder, lo:hi]
                            counts[founder, lo:hi] += usable
                            flags[founder, sample] |= np.any(usable)

        starts = np.arange(0, n_sites, window_sites)
        stops = np.minimum(n_sites, starts + window_sites)
        first_pos = int(positions[0]) if len(positions) else None
        last_pos = int(positions[-1]) if len(positions) else None
        w_first = positions[starts].tolist() if len(starts) else []
        w_last = positions[stops - 1].tolist() if len(starts) else []
        w_len = (stops - starts).tolist() if len(starts) else []
        for founder in range(k_founders):
            called = called_mask[founder]
            f_str = str(founder)
            summaries.append(
                dict(
                    Component=component_index,
                    Founder=f_str,
                    FirstVariant1Based=first_pos,
                    LastVariant1Based=last_pos,
                    BreakBefore=panel.break_before is not None,
                    BreakAfter=panel.break_after is not None,
                    MarkerCount=n_sites,
                    **_support_statistics(
                        called,
                        support[founder],
                        pooled[founder],
                        carriers=carriers[founder],
                        candidates=candidates[founder],
                    ),
                    SupportBasis=SUPPORT_BASIS,
                )
            )
            if not len(starts):
                continue
            sup_f = support[founder]
            pool_f = pooled[founder]
            c_ps = np.r_[0, np.cumsum(called, dtype=np.int64)]
            n_ps = np.r_[0, np.cumsum(np.where(called, sup_f, 0), dtype=np.int64)]
            p_ps = np.r_[0, np.cumsum(np.where(called, pool_f, 0), dtype=np.int64)]
            z0_ps = np.r_[0, np.cumsum(called & (sup_f == 0), dtype=np.int64)]
            z1_ps = np.r_[0, np.cumsum(called & ((sup_f + pool_f) == 0), dtype=np.int64)]
            c_cnt = (c_ps[stops] - c_ps[starts]).tolist()
            n_sum = (n_ps[stops] - n_ps[starts]).tolist()
            p_sum = (p_ps[stops] - p_ps[starts]).tolist()
            z0_cnt = (z0_ps[stops] - z0_ps[starts]).tolist()
            z1_cnt = (z1_ps[stops] - z1_ps[starts]).tolist()
            for w in range(len(starts)):
                cc = c_cnt[w]
                windows.append(
                    dict(
                        Component=component_index,
                        Founder=f_str,
                        FirstVariant1Based=w_first[w],
                        LastVariant1Based=w_last[w],
                        MarkerCount=w_len[w],
                        CalledAlleles=cc,
                        MissingAlleles=w_len[w] - cc,
                        CalledSitesWithoutObservedNamedCarrier=z0_cnt[w],
                        MeanObservedCarriers=None if cc == 0 else float(n_sum[w] / cc),
                        MeanObservedPooledCandidates=None if cc == 0 else float(p_sum[w] / cc),
                        CalledSitesWithoutObservedNamedOrPooledCandidate=z1_cnt[w],
                    )
                )
    search_rows = [
        dict(Level=level, FirstVariant1Based=first, LastVariant1Based=last, **record)
        for level, first, last, summary in searches
        for record in summary.records()
    ]
    return summaries, windows, search_rows


def founder_count_table(painting, searches, feedback) -> list[dict]:
    """One row per component: how firmly its founder count is determined.

    FounderCountAmbiguous is the final count step's call (the converged count pass of the last assembly level,
    which decides the reported count): True if any of its decisions has a bootstrap band containing zero, or if a
    restored best-F panel fails its own deletion test. The final count step only deletes founders, so it cannot
    cycle; count cycles occur in join searches. A join count cycle (a row that an addition of the same join search
    created is deleted again) keeps the deletion; it is undecided when that deletion is ambiguous and the cycle
    began with a decided deletion: the data could not tell the two counts apart. Join* columns count the final
    assembly's join cycles, undecided cycles and count decisions whose band contains zero over the component;
    Feedback* the same for the local-selection context assemblies, whose panels shape the final assembly's input.
    UndecidedCountCycles is JoinUndecidedCycles plus FeedbackJoinUndecidedCycles (an uncovered side counts zero).
    Empty values: no count step or no join search covers the component; UndecidedCountCycles is empty only when
    the component has neither.
    """
    join_index = _SearchOverlapIndex(searches)
    fed_index = _SearchOverlapIndex(feedback)
    rows = []
    for component_index, component in enumerate(painting.components):
        panel = component.panel
        positions = panel.positions
        if len(positions):
            first, last = int(positions[0]), int(positions[-1])
            join = join_index.query(first, last)
            fed = fed_index.query(first, last)
        else:
            first = last = None
            join = fed = (None, None, None)
        call = panel.count_call
        decisions = None if call is None else call.decisions
        undecided = [join[1], fed[1]]
        rows.append(
            dict(
                Component=component_index,
                FirstVariant1Based=first,
                LastVariant1Based=last,
                FounderRows=int(panel.released.shape[0]),
                FounderCountAmbiguous=None if call is None else call.ambiguous,
                UndecidedCountCycles=(
                    None
                    if call is None and all(part is None for part in undecided)
                    else sum(part or 0 for part in undecided)
                ),
                CountStepFoundersBefore=None if call is None else call.founders_before,
                CountStepAmbiguousDecisions=(
                    None if decisions is None else sum(bool(decision.ambiguous) for decision in decisions)
                ),
                CountStepDecisions=None
                if decisions is None
                else [
                    dict(
                        kind=decision.kind,
                        founders=decision.founders,
                        accept_larger=decision.accept_larger,
                        skipped_by_bound=decision.skipped_by_bound,
                        margin=decision.margin,
                        band=None if decision.band is None else list(decision.band),
                        ambiguous=decision.ambiguous,
                    )
                    for decision in decisions
                ],
                JoinCountCycles=join[0],
                JoinUndecidedCycles=join[1],
                JoinAmbiguousCountCalls=join[2],
                FeedbackJoinCountCycles=fed[0],
                FeedbackJoinUndecidedCycles=fed[1],
                FeedbackJoinAmbiguousCountCalls=fed[2],
            )
        )
    return rows


def sample_switch_table(painting, input_ids=None):
    """Painted switches per sample on one chromosome, relative to the cohort median.

    Counts are the painter's own biological switches (minimum homologue label changes of the Viterbi state
    path; a pure track swap is gauge), summed over the chromosome's components. The median is taken over samples
    painted in at least one component and is not split by generation. A sample far above it is one the founder
    panel does not explain as a founder mosaic (for example foreign reads, or a haplotype missing from the panel),
    or it marks a panel error. Diagnostic only: nothing is filtered or reweighted.
    """
    import pandas as pd

    count = len(painting.sample_ids)
    switches = np.zeros(count, dtype=np.int64)
    painted = np.zeros(count, dtype=np.int64)
    for component in painting.components:
        switches += np.asarray(component.switch_counts, dtype=np.int64)
        painted += np.asarray(component.eligible, dtype=bool)
    median = float(np.median(switches[painted > 0])) if np.any(painted) else float("nan")
    ratio = np.full(count, np.nan)
    if median > 0:
        ratio[painted > 0] = switches[painted > 0] / median
    frame = pd.DataFrame(
        dict(
            SampleIndex=np.arange(count),
            SampleID=list(painting.sample_ids),
            PaintedComponents=painted,
            PaintedSwitches=switches,
            CohortMedianSwitches=median,
            SwitchesOverCohortMedian=ratio,
        )
    )
    if input_ids is not None:
        # the records hold the canonical sample order; SampleIndex is the input (VCF) position.
        from .tables import frame_in_input_order

        position = {str(name): index for index, name in enumerate(input_ids)}
        frame["SampleIndex"] = [position.get(str(name), -1) for name in frame["SampleID"]]
        frame = frame_in_input_order(frame, input_ids, column="SampleID")
    return frame


def contig_painting(
    output: str | Path,
    results: Results,
    contig: str,
    *,
    reuse: Collection[str] = frozenset(),
    painting_identity: Any = None,
):
    """Publish all painting tables from the typed results report view: the published calls (at the shared release
    posterior, Painting.published), not the evidence release later stages read."""
    reused = reuse_names(reuse, "painting")
    missing = frozenset(name for name in PAINTING_TABLES if table_filename(name) not in reused)
    if not missing:
        return contig, {}

    need_support = bool(missing & {"founder_support", "founder_support_windows"})
    need_search_tables = bool(
        missing & {"assembly_search", "assembly_search_shadow_alternatives", "assembly_search_items"}
    )
    need_counts = "founder_counts" in missing
    need_switches = "sample_switches" in missing
    need_segments = "sample_segments" in missing
    need_continuity = "label_continuity" in missing
    need_model = "painting_model" in missing

    need_panels = need_support or need_counts
    need_painting = need_panels or need_switches or need_segments or need_continuity or need_model
    need_only_continuity = need_continuity and not (need_panels or need_switches or need_segments or need_model)
    need_observed = need_support
    need_searches = need_search_tables or need_counts
    need_feedback = need_counts

    ident = _single_identity(painting_identity)
    if len(missing) == len(PAINTING_TABLES) and ident is None:
        view = results.painting_report(contig)
    elif hasattr(results, "_painting_report_subset"):
        view = results._painting_report_subset(
            contig,
            need_painting=need_painting,
            need_panels=need_panels,
            need_only_continuity=need_only_continuity,
            need_observed=need_observed,
            need_searches=need_searches,
            need_feedback=need_feedback,
            painting_identity=ident,
        )
    else:
        view = results.painting_report(contig)
    if view is None:
        raise InvariantError(f"{contig}: painting report requires a published painting product")
    painting_obj = view.painting
    if painting_obj is not None and (need_support or need_segments) and hasattr(painting_obj, "published"):
        painting_obj = painting_obj.published()
    return contig_part(
        output,
        "painting",
        contig,
        painting_frames(
            painting_obj,
            view.positions,
            view.observed,
            view.searches,
            view.feedback_searches,
            results.input_sample_ids,
            tables=missing,
        ),
    )


def painting_frames(
    painting,
    positions,
    observed,
    searches=(),
    feedback=(),
    input_ids=None,
    *,
    tables: Collection[str] | None = None,
):
    """Format painting tables, including the run calibration estimates; inputs are recorded views."""
    import pandas as pd

    wanted = frozenset(PAINTING_TABLES) if tables is None else frozenset(tables)
    need_support = bool(wanted & {"founder_support", "founder_support_windows"})
    need_search_tables = bool(
        wanted & {"assembly_search", "assembly_search_shadow_alternatives", "assembly_search_items"}
    )

    support = windows = search_rows = None
    if need_support:
        support, windows, search_rows = founder_support_tables(
            painting, positions, observed, searches if need_search_tables else ()
        )
    elif need_search_tables:
        search_rows = [
            dict(Level=level, FirstVariant1Based=first, LastVariant1Based=last, **record)
            for level, first, last, summary in searches
            for record in summary.records()
        ]

    search_parents = alternatives = search_items = None
    if need_search_tables:
        search_parents, alternatives, search_items = assembly_search_tables(
            search_rows,
            need_parents="assembly_search" in wanted,
            need_alternatives="assembly_search_shadow_alternatives" in wanted,
            need_items="assembly_search_items" in wanted,
        )

    frames: dict[str, Any] = {}
    if "founder_support" in wanted:
        frames["founder_support"] = pd.DataFrame(support, columns=None if support else FOUNDER_SUPPORT_COLUMNS)
    if "founder_support_windows" in wanted:
        frames["founder_support_windows"] = pd.DataFrame(
            windows, columns=None if windows else FOUNDER_SUPPORT_WINDOW_COLUMNS
        )
    if "assembly_search" in wanted:
        frames["assembly_search"] = pd.DataFrame(
            search_parents, columns=None if search_parents else ASSEMBLY_SEARCH_PREFIX_COLUMNS
        )
    if "sample_switches" in wanted:
        frames["sample_switches"] = sample_switch_table(painting, input_ids)
    if "founder_counts" in wanted:
        counts = founder_count_table(painting, searches, feedback)
        frames["founder_counts"] = pd.DataFrame(counts, columns=None if counts else FOUNDER_COUNT_COLUMNS)
    if "assembly_search_shadow_alternatives" in wanted:
        frames["assembly_search_shadow_alternatives"] = pd.DataFrame(alternatives, columns=SHADOW_ALTERNATIVE_COLUMNS)
    if "assembly_search_items" in wanted:
        frames["assembly_search_items"] = pd.DataFrame(search_items, columns=SEARCH_ITEM_COLUMNS)
    if "sample_segments" in wanted:
        frames["sample_segments"] = pd.DataFrame(segment_rows(painting, input_ids), columns=SEGMENT_COLUMNS)
    if "label_continuity" in wanted:
        frames["label_continuity"] = pd.DataFrame(label_continuity_rows(painting), columns=CONTINUITY_COLUMNS)
    if "painting_model" in wanted:
        frames["painting_model"] = pd.DataFrame(painting_model_rows(painting), columns=MODEL_COLUMNS)
    return frames


def write_painting(
    output,
    parts,
    *,
    results=None,
    reuse: Collection[str] = frozenset(),
    contamination: Any = None,
) -> list[Path]:
    """Publish all run-level painting tables in configured contig order. With ``results`` and a published contamination
    decision, sample_switches.csv gains each library's contamination tier (4.22 QC A: the owner's tier policy marks the
    library and its downstream calls; quality/contamination.csv)."""
    reused = reuse_names(reuse, "painting")
    paths = write_contig_tables(
        output,
        "painting",
        parts,
        reuse=reuse,
        table_names=PAINTING_TABLES if parts else None,
    )
    if "sample_switches.csv" in reused:
        return paths
    ident = _single_identity(contamination)
    if results is None:
        decision = None
    elif ident is not None and hasattr(results, "_contamination_by_identity"):
        decision = results._contamination_by_identity(ident)
    else:
        decision = results.contamination()
    if decision is not None:
        import csv

        from ...core.files import atomic_path
        from .quality import contamination_tiers

        tiers = contamination_tiers(decision)
        for path in paths:
            if Path(path).name == "sample_switches.csv" and Path(path).exists():
                with Path(path).open(newline="") as source, atomic_path(path) as temporary:
                    reader = csv.reader(source)
                    header = next(reader, None)
                    if header is None:
                        continue
                    sample_col = header.index("sample")
                    with temporary.open("w", newline="") as target:
                        writer = csv.writer(target, lineterminator="\n")
                        writer.writerow([*header, "contamination_tier"])
                        for row in reader:
                            writer.writerow([*row, tiers.get(row[sample_col], "clean")])
    return paths


SEGMENT_COLUMNS = ("SampleID", "Component", "Track", "Start", "End", "Status", "Label", "Rows")
"""Columns in published order.

    SampleID: sample identifier (text).
    Component: zero-based component index (1).
    Track: homologue gauge, 0 or 1 (1).
    Start: inclusive segment start (bp).
    End: exclusive segment end (bp).
    Status: TrackStatus enum name (text).
    Label: named founder row or empty for an unresolved label (text).
    Rows: semicolon-separated candidate founder rows (text).
"""
CONTINUITY_COLUMNS = (
    "Component",
    "AtomicSpan",
    "Position",
    "RowA",
    "RowB",
    "ScoreGainSwitches",
    "PaintedSwitchChange",
    "Winners",
    "Losers",
    "WinnersAtoB",
    "WinnersBtoA",
    "Identity",
)
"""Columns in published order.

    Component: zero-based component index (1).
    AtomicSpan: atomic span (1).
    Position: position (bp).
    RowA: row a (1).
    RowB: row b (1).
    ScoreGainSwitches: net marginal log-likelihood gain (median switch costs).
    PaintedSwitchChange: signed change in the number of painted switches (switches).
    Winners: samples with fewer painted switches (samples).
    Losers: samples with more painted switches (samples).
    WinnersAtoB: winners ato b (1).
    WinnersBtoA: winners bto a (1).
    Identity: identity (1).
"""


MODEL_COLUMNS = (
    "Component",
    "FirstVariant1Based",
    "LastVariant1Based",
    "Bins",
    "States",
    "ErrorCapableClasses",
    "ResetRatePerMorgan",
    "ErrorShare",
    "ErrorRunMeanBp",
    "SiteCorrelation",
    "RobustnessEpsilon",
    "EmissionDivisor",
    "PathDivisor",
    "EligibleSamples",
    "ContinuityBudgetReached",
)
"""Columns in published order.

    Component: zero-based component index (1).
    FirstVariant1Based: first variant coordinate, inclusive (bp).
    LastVariant1Based: last variant coordinate, inclusive (bp).
    Bins: bins (1).
    States: states (1).
    ErrorCapableClasses: error capable classes (1).
    ResetRatePerMorgan: the copying process's estimated reset rate per Morgan per track (Morgan^-1).
    ErrorShare: the panel-error chain's stationary share of anchored track length in error runs (1).
    ErrorRunMeanBp: the mean length of an error run that keeps its label, 1 / ((1 - share) x rate); empty without an
        error state (bp).
    EmissionDivisor: confidence divisor per full reference window (calibrated without the read state, the fixed
        PaintingParameters.confidence_divisor with it): the strength of the release posteriors and of family phase's
        confidence-weighted emissions (1).
    PathDivisor: path divisor per full reference window (calibrated without the read state, the fixed
        PaintingParameters.path_divisor with it): the strength the labels were decoded at (1).
    RobustnessEpsilon: estimated run genotype-outlier mixture mass (probability).
    SiteCorrelation: fitted within-site emission correlation (1).
    EligibleSamples: eligible samples (1).
    ContinuityBudgetReached: label continuity's search ended at its per-iteration check budget:
        candidates ranked below the budget were not checked (bool).
"""


def painting_model_rows(painting) -> list[tuple]:
    """One row per component with bins: the copying model painting estimated from all its samples
    (painting.fidelity.estimate_chain): the reset rate r, the panel-error chain's stationary share and the mean length
    of an error run that keeps its label (a share at its floor 1e-6 is a boundary fit: no support for error runs) and
    the site correlation r of the emissions' design effect."""
    rows = []
    continuity = getattr(painting, "label_continuity", ())
    for index, component in enumerate(painting.components):
        if component.bins.n_bins == 0 or len(component.states.positions) == 0:
            continue
        transitions = component.transitions
        capable = int(sum(1 for value in component.states.anchored if value))
        rows.append(
            (
                index,
                int(component.states.positions[0]),
                int(component.states.positions[-1]),
                int(component.bins.n_bins),
                int(component.states.n_states),
                capable,
                float(transitions.switch_rate),
                float(transitions.error_share),
                (1.0 / ((1.0 - transitions.error_share) * transitions.error_rate))
                if transitions.error_rate > 0 and transitions.error_share < 1 else None,
                float(transitions.site_correlation),
                float(painting.robustness_epsilon),
                float(painting.emission_divisor),
                float(painting.path_divisor),
                int(component.eligible.sum()),
                bool(getattr(continuity[index], "check_budget_reached", False)) if index < len(continuity) else False,
            )
        )
    return rows


def label_continuity_rows(painting) -> list[tuple]:
    """One row per accepted label-continuity move: Identity is 'two_way' when winners switch in both
    directions (a label exchange of two founders' carriers) and 'ambiguous' otherwise (consistent with one shared
    recombinant lineage: the relabelling is kept, the founder identity across the link is not identified)."""
    rows = []
    for component, outcome in enumerate(painting.label_continuity):
        if not outcome.accepted:
            continue
        for move in outcome.moves:
            rows.append(
                (
                    component,
                    move.atomic_span,
                    move.position,
                    move.rows[0],
                    move.rows[1],
                    round(move.score_gain_switches, 3),
                    move.painted_switch_change,
                    len(move.winners),
                    len(move.losers),
                    move.winners_forward,
                    move.winners_reverse,
                    "two_way" if move.identified else "ambiguous",
                )
            )
    return rows


# Published table schemas, including contigs that contribute no rows.
# Header spelling is normalized by the shared CSV writer.
FOUNDER_SUPPORT_COLUMNS = (
    "Component",
    "Founder",
    "FirstVariant1Based",
    "LastVariant1Based",
    "BreakBefore",
    "BreakAfter",
    "MarkerCount",
    "CalledAlleles",
    "MissingAlleles",
    "ObservedCarrierSamples",
    "CalledSitesWithoutObservedNamedCarrier",
    "MinimumObservedCarriers",
    "MeanObservedCarriers",
    "ObservedPooledCandidateSamples",
    "MeanObservedPooledCandidates",
    "CalledSitesWithoutObservedNamedOrPooledCandidate",
    "SupportBasis",
)
"""Columns in published order.

    Component: zero-based component index (1).
    Founder: founder row label within the component (1).
    FirstVariant1Based: first variant coordinate, inclusive (bp).
    LastVariant1Based: last variant coordinate, inclusive (bp).
    BreakBefore: break before (1).
    BreakAfter: break after (1).
    MarkerCount: marker count (1).
    CalledAlleles: called alleles (1).
    MissingAlleles: missing alleles (1).
    ObservedCarrierSamples: observed carrier samples (1).
    CalledSitesWithoutObservedNamedCarrier: called sites without observed named carrier (1).
    MinimumObservedCarriers: minimum named observed carriers over called alleles; empty without calls (1).
    MeanObservedCarriers: mean named observed carriers over called alleles; empty without calls (1).
    ObservedPooledCandidateSamples: observed pooled candidate samples (1).
    MeanObservedPooledCandidates: mean pooled observed candidates over called alleles; empty without calls (1).
    CalledSitesWithoutObservedNamedOrPooledCandidate: called sites without observed named or pooled candidate (1).
    SupportBasis: recorded description of named and pooled observed-carrier support (text).
"""

FOUNDER_SUPPORT_WINDOW_COLUMNS = (
    "Component",
    "Founder",
    "FirstVariant1Based",
    "LastVariant1Based",
    "MarkerCount",
    "CalledAlleles",
    "MissingAlleles",
    "CalledSitesWithoutObservedNamedCarrier",
    "MeanObservedCarriers",
    "MeanObservedPooledCandidates",
    "CalledSitesWithoutObservedNamedOrPooledCandidate",
)
"""Columns in published order.

    Component: zero-based component index (1).
    Founder: founder row label within the component (1).
    FirstVariant1Based: first variant coordinate, inclusive (bp).
    LastVariant1Based: last variant coordinate, inclusive (bp).
    MarkerCount: marker count (1).
    CalledAlleles: called alleles (1).
    MissingAlleles: missing alleles (1).
    CalledSitesWithoutObservedNamedCarrier: called sites without observed named carrier (1).
    MeanObservedCarriers: mean named observed carriers over called alleles; empty without calls (1).
    MeanObservedPooledCandidates: mean pooled observed candidates over called alleles; empty without calls (1).
    CalledSitesWithoutObservedNamedOrPooledCandidate: called sites without observed named or pooled candidate (1).
"""

ASSEMBLY_SEARCH_PREFIX_COLUMNS = ("Level", "FirstVariant1Based", "LastVariant1Based", "assembly_search_row")
"""Columns in published order.

    assembly_search_row: zero-based assembly-search row within this contig, including closing records (1).
    Level: level (1).
    FirstVariant1Based: first variant coordinate, inclusive (bp).
    LastVariant1Based: last variant coordinate, inclusive (bp).
"""

FOUNDER_COUNT_COLUMNS = (
    "Component",
    "FirstVariant1Based",
    "LastVariant1Based",
    "FounderRows",
    "FounderCountAmbiguous",
    "UndecidedCountCycles",
    "CountStepFoundersBefore",
    "CountStepAmbiguousDecisions",
    "CountStepDecisions",
    "JoinCountCycles",
    "JoinUndecidedCycles",
    "JoinAmbiguousCountCalls",
    "FeedbackJoinCountCycles",
    "FeedbackJoinUndecidedCycles",
    "FeedbackJoinAmbiguousCountCalls",
)
"""Columns in published order.

    Component: zero-based component index (1).
    FirstVariant1Based: first variant coordinate, inclusive (bp).
    LastVariant1Based: last variant coordinate, inclusive (bp).
    FounderRows: founder rows (1).
    FounderCountAmbiguous: founder count ambiguous (1).
    UndecidedCountCycles: undecided count cycles of the final and feedback join searches (1).
    CountStepFoundersBefore: count step founders before (1).
    CountStepAmbiguousDecisions: count step ambiguous decisions (1).
    CountStepDecisions: JSON list of the recorded count-step decisions (text).
    JoinCountCycles: join count cycles (1).
    JoinUndecidedCycles: join undecided cycles (1).
    JoinAmbiguousCountCalls: join ambiguous count calls (1).
    FeedbackJoinCountCycles: feedback join count cycles (1).
    FeedbackJoinUndecidedCycles: feedback join undecided cycles (1).
    FeedbackJoinAmbiguousCountCalls: feedback join ambiguous count calls (1).
"""

SAMPLE_SWITCH_COLUMNS = (
    "SampleIndex",
    "SampleID",
    "PaintedComponents",
    "PaintedSwitches",
    "CohortMedianSwitches",
    "SwitchesOverCohortMedian",
    "ContaminationTier",
)
"""Columns in published order.

    SampleIndex: zero-based input sample index (1).
    SampleID: sample identifier (text).
    PaintedComponents: painted components (1).
    PaintedSwitches: painted switches (1).
    CohortMedianSwitches: cohort median switches (1).
    SwitchesOverCohortMedian: painted switches divided by the cohort median; NaN if median is not positive (1).
    ContaminationTier: the library's contamination tier, clean, corrected or interpret_with_care, as in
        quality/contamination.csv; present when the run's contamination decision is published (text).
"""

CALIBRATION_DIVISOR_COLUMNS = (
    "contig", "divisor", "fold", "log_predictive_density", "path_score", "cells", "selected", "selected_path"
)
"""Columns in published order.

    contig: contig name or RUN for the pooled objective (text).
    divisor: candidate full-reference-window divisor (1).
    fold: zero-based held-out fold, or -1 for the pooled objective (1).
    log_predictive_density: held-out posterior predictive density sum: the confidence objective (nats).
    path_score: held-out log score of the decoded label pair: the path objective (nats).
    cells: observed held-out sample-site cells (1).
    selected: selected run-level confidence divisor (bool).
    selected_path: selected run-level path divisor (bool).
"""


def _sharing_diagnostic(directory, identity, compute):
    """Publish the run-level diagnostic once per checked derivation; repeated reports reuse its record."""
    from .tables import write_json

    path = directory / "read_sharing_diagnostic.json"
    if path.is_file():
        try:
            record = json.loads(path.read_text())
            if isinstance(record, dict) and record.get("derivation") == identity and "payload" in record:
                return path, record["payload"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
    value = compute()
    write_json(path, dict(derivation=identity, payload=value))
    return path, value


def _diagnostic_summary(record: Path, diagnostic: Mapping[str, Any]) -> dict[str, Any]:
    """Concise summary referencing read_sharing_diagnostic.json without duplicating its full payload (A32-20)."""
    libraries = diagnostic.get("libraries", ())
    return dict(
        file=record.name,
        schema=diagnostic.get("schema"),
        libraries=[
            {
                key: row[key]
                for key in ("library", "samples", "active_samples", "contigs", "T",
                            "winning_length_bp", "approximate_conditional_p")
                if key in row
            }
            for row in libraries
            if isinstance(row, Mapping)
        ],
    )


def write_calibration(output, results, *, reuse: Collection[str] = frozenset()):
    """Publish pooled and per-contig calibration objectives, estimates and measured task seconds."""
    import pandas as pd

    from ...results.read_sharing import calibration_report_inputs
    from .tables import write_frame, write_json

    directory = Path(output) / "painting"
    reused = reuse_names(reuse, "painting")
    cal_path = directory / "calibration.json"
    diag_path = directory / "read_sharing_diagnostic.json"
    div_path = directory / "calibration_divisor.csv"
    if {"calibration.json", "read_sharing_diagnostic.json", "calibration_divisor.csv"} <= reused:
        return [cal_path, diag_path, div_path]
    inputs = calibration_report_inputs(results)
    if inputs is None:
        return []
    value, identity, compute = inputs
    divisor, path = value["confidence_divisor"], value["path_divisor"]
    has_divisors = any(c["rows"] for c in value["divisor_contigs"]) or bool(value["divisor_pooled"])
    if "calibration.json" in reused and "read_sharing_diagnostic.json" in reused:
        written = [cal_path, diag_path]
    else:
        record, diagnostic = _sharing_diagnostic(directory, identity, compute)
        written = [
            cal_path
            if "calibration.json" in reused
            else write_json(
                cal_path,
                {**value, diagnostic["label"]: _diagnostic_summary(record, diagnostic)},
            ),
            record,
        ]
    if has_divisors:
        if "calibration_divisor.csv" in reused:
            written.append(div_path)
        else:
            divisors = [
                (c["contig"], d, f, score, path_score, cells, d == divisor, d == path)
                for c in value["divisor_contigs"]
                for d, f, score, cells, path_score in c["rows"]
            ]
            divisors.extend(
                ("RUN", d, -1, score, path_score, cells, d == divisor, d == path)
                for d, score, cells, path_score in value["divisor_pooled"]
            )
            written.append(
                write_frame(
                    div_path,
                    pd.DataFrame(divisors, columns=CALIBRATION_DIVISOR_COLUMNS),
                )
            )
    return written
