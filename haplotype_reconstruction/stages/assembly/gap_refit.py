"""Run post-exchange cavity-zipper unmasking and 1-carrier gap refit on final assembly components.

Owns: loading founder-view evidence for the contig, building component arrays from the post-exchange
prepared panels, running ``science.assembly.alleles.gap_refit.gap_refit_component`` on each component,
appending gap-refit prepared rows to the product's exchange record (``donor = -1``), and rebinding
matching ``release_alternatives`` panels so exact continuity/content release masks remain intact.
Science decides every unmask and allele call; nothing here estimates an allele.
Method: docs/methods/assembly.md#gap-refit.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from time import perf_counter, process_time
from typing import Any

import numba
import numpy as np

from haplotype_reconstruction.contracts.assembly import ReleaseFamily, release_family_kind
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.likelihoods import CodedLikelihoods, gather_likelihoods
from haplotype_reconstruction.contracts.observations import PairArray, gather_observed
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.engine.records import record_diagnostic
from haplotype_reconstruction.science.assembly import orders as tie_orders
from haplotype_reconstruction.science.assembly.alleles.cavity import endpoint_midpoint_intervals
from haplotype_reconstruction.science.assembly.alleles.gap_refit import (
    component_multiplicity,
    gap_refit_component,
)
from haplotype_reconstruction.science.assembly.parameters import BRANCH_LIMIT, GapRefitParameters
from haplotype_reconstruction.science.assembly.release import COUNT_UNVERIFIED, budget_overflow, continuity
from haplotype_reconstruction.science.shared.misfit import cohort_law
from haplotype_reconstruction.science.shared.observation import background_likelihoods, mix_likelihoods
from haplotype_reconstruction.science.shared.parameters import COPYING_RATE
from haplotype_reconstruction.store.mapped import scratch_arrays

from .exchange import _append_panel_rows, apply_exchange, empty_exchange, encode_exchange, exchange_rows

__all__ = [
    "GapRefitSource",
    "GapEvidence",
    "open_gap_evidence",
    "gap_refit_components",
]


@dataclass(frozen=True)
class GapRefitSource:
    """Picklable capability to load founder-view evidence for the final assembly's gap refit."""

    root: str
    contig: str
    unknown_mass: float
    redraw_rate: float = COPYING_RATE
    search_alleles_reversed: bool = False


@dataclass(frozen=True)
class GapEvidence:
    """In-memory founder-view evidence and observation rates for one contig's gap refit."""

    positions: np.ndarray
    likelihoods: np.ndarray | CodedLikelihoods
    observed: np.ndarray | PairArray
    loo_frequencies: np.ndarray | None
    outlier_rate: float
    allele_misread: float = 0.0
    unknown_mass: float = 0.01
    redraw_rate: float = COPYING_RATE
    search_alleles_reversed: bool = False


def open_gap_evidence(source: GapRefitSource) -> GapEvidence:
    """Load checked founder-view evidence and pre-calibration observation rates for ``source``."""
    from ..evidence import records as evidence_records
    from ..inputs.products import task_inputs
    from ..observation import records as observation_records

    reader, store = task_inputs(source.root)
    request = evidence_records.result_reader(store, reader.manifest, product="evidence", contig=source.contig)
    evidence = reader.require(request, source.contig)
    founder = evidence.founder_view()
    return GapEvidence(
        positions=np.asarray(founder.positions, dtype=np.int64),
        likelihoods=founder.likelihoods,
        observed=founder.observed,
        loo_frequencies=founder.loo_frequencies,
        outlier_rate=float(observation_records.outlier_rate_blocks(reader, store)),
        allele_misread=float(observation_records.allele_misread()),
        unknown_mass=float(source.unknown_mass),
        redraw_rate=float(source.redraw_rate),
        search_alleles_reversed=bool(source.search_alleles_reversed),
    )


def _component_arrays(
    component: FounderComponent, panels: Sequence[PreparedPanel]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble ``(h_inf, h_rel, kept, starts, stops, positions)`` for one component."""
    rows = np.asarray(component.rows, dtype=np.int64)
    founders, blocks = rows.shape
    lengths = [int(panel.sites) for panel in panels]
    starts = np.zeros(blocks, dtype=np.int64)
    if blocks > 1:
        np.cumsum(lengths[:-1], out=starts[1:])
    stops = np.empty(blocks, dtype=np.int64)
    if blocks > 1:
        stops[:-1] = starts[1:]
    total_sites = int(sum(lengths))
    stops[-1] = total_sites

    h_inf = np.full((founders, total_sites), -1, dtype=np.int8)
    h_rel = np.full((founders, total_sites), -1, dtype=np.int8)
    kept = np.zeros(total_sites, dtype=np.bool_)
    positions = np.empty(total_sites, dtype=np.int64)
    for b, panel in enumerate(panels):
        lo, hi = int(starts[b]), int(stops[b])
        pos = np.asarray(panel.positions, dtype=np.int64)
        positions[lo:hi] = pos
        kept[lo:hi] = np.asarray(panel.kept, dtype=np.bool_)
        inf = np.asarray(panel.inference, dtype=np.int8)
        rel = np.asarray(panel.released, dtype=np.int8)
        col = rows[:, b]
        h_inf[:, lo:hi] = inf[col]
        h_rel[:, lo:hi] = rel[col]
    return h_inf, h_rel, kept, starts, stops, positions


def _row_multiset(panel: np.ndarray) -> list[bytes]:
    return sorted(row.tobytes() for row in panel)


def _unique_row_map(panel: np.ndarray) -> dict[bytes, int]:
    keys = [row.tobytes() for row in panel]
    counts: Counter[bytes] = Counter(keys)
    return {key: idx for idx, key in enumerate(keys) if counts[key] == 1}


def _row_id_map(
    b_unique: Mapping[bytes, int],
    k_before: int,
    sub_slice: np.ndarray,
    *,
    require_multiset: list[bytes] | None = None,
) -> list[int]:
    """Map each row ``e_r`` unique in ``sub_before`` slice to its unique row ``p_r`` in ``sub_slice``, else -1."""
    mapping = [-1] * k_before
    s_keys = [row.tobytes() for row in sub_slice]
    if require_multiset is not None and sorted(s_keys) != require_multiset:
        return mapping
    s_counts: Counter[bytes] = Counter(s_keys)
    s_unique = {key: idx for idx, key in enumerate(s_keys) if s_counts[key] == 1}
    for key, e_r in b_unique.items():
        p_r = s_unique.get(key)
        if p_r is not None:
            mapping[e_r] = p_r
    return mapping


def _max_lcp_rows(panel: np.ndarray) -> np.ndarray:
    """int32[M, W]: ``out[r, a] = max_{r2 != r} lcp(panel[r, a:], panel[r2, a:])`` in O(M^2 W) time, O(M W) RAM."""
    rows, width = panel.shape
    out = np.zeros((rows, width), dtype=np.int32)
    if rows <= 1 or width == 0:
        return out
    idx = np.arange(width, dtype=np.int32)
    for r1 in range(rows - 1):
        row1 = panel[r1]
        for r2 in range(r1 + 1, rows):
            next_neq = np.minimum.accumulate(np.where(row1 == panel[r2], width, idx)[::-1])[::-1]
            lcp = next_neq - idx
            np.maximum(out[r1], lcp, out=out[r1])
            np.maximum(out[r2], lcp, out=out[r2])
    return out


def _apply_multiset_rebind(
    arr: np.ndarray,
    sub: np.ndarray,
    sub_before: np.ndarray,
    sub_after: np.ndarray,
    changed_rows: Sequence[int],
    changed_cols: Mapping[int, np.ndarray],
    offset: int,
) -> bool:
    """Fast-path rebind when ``sub`` has the exact same row multiset as ``sub_before``."""
    sub_unique = _unique_row_map(sub)
    for e_r in changed_rows:
        p_r = sub_unique.get(sub_before[e_r].tobytes())
        if p_r is None:
            return False
        for j in changed_cols[e_r]:
            arr[p_r, offset + int(j)] = sub_after[e_r, int(j)]
    return True


def _rebind_panel_cap(founders: int) -> int:
    """O(K) panel-count cap for exact family rebinding so ``_rebind_family`` stays ``<= O(K^3 W)``."""
    return max(BRANCH_LIMIT, 2 * max(1, int(founders)))


def _is_biological_rebindable(family: Mapping[str, Any]) -> bool:
    """True when ``family`` is a resolved biological family eligible for exact rebinding (ignoring panel cap)."""
    if family.get("unresolved_search", False) or family.get(COUNT_UNVERIFIED, False) or budget_overflow(family):
        return False
    status = str(family.get("status", "") or "")
    return release_family_kind(status) == "biological" and status != "unperformed_budget"


def _skip_rebind(family: Mapping[str, Any], max_panels: int) -> bool:
    """Skip empty, unresolved, budget-overflow, diagnostic, or oversized families in O(1)."""
    panels = family.get("panels")
    if not panels or len(panels) > max_panels:
        return True
    return not _is_biological_rebindable(family)


def _same_k_layout(
    width: int,
    cuts_before: tuple[int, ...],
    intervals_before: tuple[tuple[int, int], ...],
    bad_set: set[int],
) -> tuple[np.ndarray, list[tuple[int, int]], np.ndarray, list[np.ndarray]]:
    """Assign each column its cut-segment id and switch-free non-bad zone id in O(W + |intervals|) time/RAM."""
    col_seg_id = np.full(width, -1, dtype=np.int32)
    seg_bounds: list[tuple[int, int]] = []
    edges = (0, *cuts_before, width)
    for seg_lo, seg_hi in zip(edges[:-1], edges[1:], strict=True):
        if seg_lo not in bad_set:
            sid = len(seg_bounds)
            seg_bounds.append((int(seg_lo), int(seg_hi)))
            col_seg_id[seg_lo:seg_hi] = sid

    col_zone_id = np.full(width, -1, dtype=np.int32)
    zone_cols: list[np.ndarray] = []
    if width == 0:
        return col_seg_id, seg_bounds, col_zone_id, zone_cols
    covered = np.zeros(width + 1, dtype=np.int32)
    max_b = np.zeros(width, dtype=np.int32)
    min_a = np.full(width, width, dtype=np.int32)
    for a, b in intervals_before:
        ai, bi = int(a), int(b)
        if ai < bi:
            ca, cb = max(0, ai), min(width, bi)
            if ca < cb:
                covered[ca] += 1
                covered[cb] -= 1
        if 0 <= bi < width and bi > max_b[bi]:
            max_b[bi] = bi
        if 0 < ai <= width and ai < min_a[ai - 1]:
            min_a[ai - 1] = ai
    is_cov = np.cumsum(covered[:-1]) > 0
    z_lo_arr = np.maximum.accumulate(max_b)
    z_hi_arr = np.minimum.accumulate(min_a[::-1])[::-1]
    good_cols = np.asarray([c for c in range(width) if c not in bad_set], dtype=np.int32)
    zone_by_span: dict[tuple[int, int], int] = {}
    prev_span: tuple[int, int] | None = None
    prev_zid = -1
    for j in range(width):
        if is_cov[j]:
            prev_span = None
            continue
        span = (int(z_lo_arr[j]), int(z_hi_arr[j]))
        if span != prev_span:
            prev_span = span
            zid = zone_by_span.get(span)
            if zid is None:
                g_lo = int(bisect_left(good_cols, span[0]))
                g_hi = int(bisect_left(good_cols, span[1]))
                if g_hi > g_lo:
                    zid = len(zone_cols)
                    zone_cols.append(good_cols[g_lo:g_hi])
                else:
                    zid = -1
                zone_by_span[span] = zid
            prev_zid = zid
        col_zone_id[j] = prev_zid
    return col_seg_id, seg_bounds, col_zone_id, zone_cols


def _rebind_family(
    panels: Sequence[np.ndarray],
    clipped: Sequence[np.ndarray],
    sub_before: np.ndarray,
    sub_after: np.ndarray,
    sub_key: list[bytes],
    changed_rows: Sequence[int],
    changed_cols: Mapping[int, np.ndarray],
    lo: int,
    src_start: int,
    cuts_before: tuple[int, ...],
    intervals_before: tuple[tuple[int, int], ...],
    bad_before: tuple[int, ...],
    *,
    same_k: bool,
    clipped_same: Sequence[bool] | None = None,
) -> tuple[np.ndarray, ...] | None:
    """Rebind every panel in one release family (same-K or unequal-K), preserving exact continuity."""
    k_before = len(sub_before)
    if len(panels) > _rebind_panel_cap(k_before):
        return None
    width = sub_before.shape[1]
    offset = lo - src_start
    new_panels: list[np.ndarray] = []

    if same_k:
        bad_set = set(bad_before)
        col_seg_id, seg_bounds, col_zone_id, zone_cols = _same_k_layout(
            width, cuts_before, intervals_before, bad_set
        )
        before_seg_unique: dict[int, dict[bytes, int]] = {}
        before_zone_info: dict[int, tuple[list[bytes], dict[bytes, int]]] = {}
    else:
        max_lcp_bb: np.ndarray | None = None
        idx_w: np.ndarray | None = None
        before_full_keys = {e_r: sub_before[e_r].tobytes() for e_r in changed_rows}

    for p_idx, (value, sub) in enumerate(zip(panels, clipped, strict=True)):
        arr = np.array(value, dtype=np.int32, copy=True)
        is_same = _row_multiset(sub) == sub_key if clipped_same is None else clipped_same[p_idx]
        if is_same:
            if not _apply_multiset_rebind(arr, sub, sub_before, sub_after, changed_rows, changed_cols, offset):
                return None
            new_panels.append(arr)
            continue

        written: set[tuple[int, int]] = set()

        if same_k:
            sub_seg_maps: dict[int, list[int]] = {}
            sub_zone_maps: dict[int, list[int]] = {}
            for e_r in changed_rows:
                for j_raw in changed_cols[e_r]:
                    j = int(j_raw)
                    p_r = -1
                    if j not in bad_set:
                        sid = int(col_seg_id[j])
                        if sid >= 0:
                            s_map = sub_seg_maps.get(sid)
                            if s_map is None:
                                s_lo, s_hi = seg_bounds[sid]
                                b_unique = before_seg_unique.get(sid)
                                if b_unique is None:
                                    b_unique = before_seg_unique[sid] = _unique_row_map(sub_before[:, s_lo:s_hi])
                                s_map = sub_seg_maps[sid] = _row_id_map(b_unique, k_before, sub[:, s_lo:s_hi])
                            p_r = s_map[e_r]
                    if p_r < 0:
                        zid = int(col_zone_id[j])
                        if zid >= 0:
                            z_map = sub_zone_maps.get(zid)
                            if z_map is None:
                                z_cols = zone_cols[zid]
                                b_info = before_zone_info.get(zid)
                                if b_info is None:
                                    z_before = sub_before[:, z_cols]
                                    b_keys = [row.tobytes() for row in z_before]
                                    b_counts: Counter[bytes] = Counter(b_keys)
                                    b_info = before_zone_info[zid] = (
                                        sorted(b_keys),
                                        {key: idx for idx, key in enumerate(b_keys) if b_counts[key] == 1},
                                    )
                                z_map = sub_zone_maps[zid] = _row_id_map(
                                    b_info[1], k_before, sub[:, z_cols], require_multiset=b_info[0]
                                )
                            p_r = z_map[e_r]
                    if p_r < 0 or (p_r, j) in written:
                        return None
                    if j not in bad_set:
                        if int(sub[p_r, j]) != int(sub_before[e_r, j]):
                            return None
                        arr[p_r, offset + j] = sub_after[e_r, j]
                        written.add((p_r, j))
                    elif int(sub[p_r, j]) == int(sub_before[e_r, j]):
                        arr[p_r, offset + j] = sub_after[e_r, j]
                        written.add((p_r, j))
        else:
            sub_keys = [row.tobytes() for row in sub]
            sub_full_counts: Counter[bytes] = Counter(sub_keys)
            sub_unique_full = {key: idx for idx, key in enumerate(sub_keys) if sub_full_counts[key] == 1}
            max_lcp_ss: np.ndarray | None = None
            for e_r in changed_rows:
                full_key = before_full_keys[e_r]
                if sub_full_counts[full_key] > 1:
                    return None
                if full_key in sub_unique_full:
                    p_r = sub_unique_full[full_key]
                    for j_raw in changed_cols[e_r]:
                        j = int(j_raw)
                        if (p_r, j) in written or int(sub[p_r, j]) != int(sub_before[e_r, j]):
                            return None
                        arr[p_r, offset + j] = sub_after[e_r, j]
                        written.add((p_r, j))
                    continue
                cols_arr = np.asarray(changed_cols[e_r], dtype=np.int64)
                if cols_arr.size == 0:
                    continue
                if max_lcp_bb is None:
                    max_lcp_bb = _max_lcp_rows(sub_before)
                if max_lcp_ss is None:
                    max_lcp_ss = _max_lcp_rows(sub)
                if idx_w is None:
                    idx_w = np.arange(width, dtype=np.int32)
                b_row = sub_before[e_r]
                b_lcp = max_lcp_bb[e_r]
                cand_row = np.full(cols_arr.size, -1, dtype=np.int32)
                cand_cnt = np.zeros(cols_arr.size, dtype=np.int32)
                for p_r in range(len(sub)):
                    eq = sub[p_r] == b_row
                    eq_c = eq[cols_arr]
                    if not np.any(eq_c):
                        continue
                    run_start = np.maximum.accumulate(np.where(eq, -1, idx_w)) + 1
                    run_end = np.minimum.accumulate(np.where(eq, width, idx_w)[::-1])[::-1]
                    hit = np.flatnonzero(eq_c)
                    hit_cols = cols_arr[hit]
                    a_c = run_start[hit_cols]
                    b_c = run_end[hit_cols]
                    ok = (a_c + b_lcp[a_c] < b_c) & (a_c + max_lcp_ss[p_r, a_c] < b_c)
                    if np.any(ok):
                        good = hit[ok]
                        cand_cnt[good] += 1
                        cand_row[good] = p_r
                if not np.all(cand_cnt == 1):
                    return None
                for j, p_r in zip(cols_arr.tolist(), cand_row.tolist(), strict=True):
                    if (p_r, j) in written:
                        return None
                    arr[p_r, offset + j] = sub_after[e_r, j]
                    written.add((p_r, j))
        new_panels.append(arr)

    new_clipped = [arr[:, offset : offset + width] for arr in new_panels]
    if continuity(new_clipped) != (cuts_before, intervals_before, bad_before):
        return None
    new_key = _row_multiset(sub_after)
    if not any(_row_multiset(nc) == new_key for nc in new_clipped):
        return None
    if not same_k:
        # Verify multiplicity agreement on every touched column (never fabricate disagreement on innocent partners)
        # and preserve every originally unique shared full path.
        touched_cols = np.flatnonzero(np.any(sub_before != sub_after, axis=0))
        for j_raw in touched_cols:
            j = int(j_raw)
            m_before = [Counter(s[:, j].tolist()) for s in clipped]
            m_after = [Counter(s[:, j].tolist()) for s in new_clipped]
            for old_id in set(sub_before[:, j].tolist()):
                if (len({c[old_id] for c in m_before}) == 1) != (len({c[old_id] for c in m_after}) == 1):
                    return None
            for e_r in changed_rows:
                if int(sub_before[e_r, j]) != int(sub_after[e_r, j]):
                    new_id = int(sub_after[e_r, j])
                    if len({c[new_id] for c in m_after}) != 1:
                        return None
        before_full = [Counter(row.tobytes() for row in s) for s in clipped]
        after_full = [Counter(row.tobytes() for row in s) for s in new_clipped]
        for r in range(len(sub_before)):
            if all(c[sub_before[r].tobytes()] == 1 for c in before_full):
                if not all(c[sub_after[r].tobytes()] == 1 for c in after_full):
                    return None
    return tuple(new_panels)


def _rebind_release_alternatives(
    alternatives: Sequence[ReleaseFamily],
    component: FounderComponent,
    old_rows: np.ndarray,
    new_rows: np.ndarray,
    origin: np.ndarray | None,
    *,
    skipped_panel_cap: list[int] | None = None,
) -> tuple[ReleaseFamily, ...]:
    """Carry gap-refit row substitutions onto matching release-alternative families.

    Substitutes only cells that gap refit changed (in pre-tail-exchange entry coordinates when
    ``origin`` is present). Equal-K panels are rebound within each cut-separated common-continuity
    segment (or switch-free non-bad zone); unequal-K panels are rebound via exact unique full or
    contiguous segment paths. Every rebound family is verified to preserve ``continuity(clipped)``
    exactly across all panels (and exact multiplicity / shared-row invariants for unequal-K); any
    family that cannot be cleanly rebound without altering continuity is left completely unmodified
    so ``release_founders`` honestly reports ``UNRESOLVED_FINAL_CORRESPONDENCE``.
    """
    old_arr = np.asarray(old_rows, dtype=np.int32)
    new_arr = np.asarray(new_rows, dtype=np.int32)
    if origin is None:
        entry_before = old_arr
        entry_after = new_arr
    else:
        origin_arr = np.asarray(origin, dtype=np.int32)
        blocks = np.arange(old_arr.shape[1])
        entry_before = np.empty_like(old_arr)
        entry_before[origin_arr, blocks] = old_arr
        entry_after = np.empty_like(new_arr)
        entry_after[origin_arr, blocks] = new_arr

    changed_mask = entry_before != entry_after
    if not np.any(changed_mask):
        return tuple(alternatives)

    c_start, c_stop = int(component.start), int(component.stop)
    max_panels = _rebind_panel_cap(len(entry_before))
    updated: list[ReleaseFamily] = []
    for family in alternatives:
        if _skip_rebind(family, max_panels):
            panels = family.get("panels")
            if panels and len(panels) > max_panels and _is_biological_rebindable(family):
                src_start, src_stop = int(family["start"]), int(family["stop"])
                lo, hi = max(c_start, src_start), min(c_stop, src_stop)
                if lo < hi and np.any(changed_mask[:, lo - c_start : hi - c_start]):
                    if skipped_panel_cap is not None:
                        skipped_panel_cap[0] += 1
                    record_diagnostic(
                        f"[gap refit component {c_start}-{c_stop}] skipped exact rebind of biological "
                        f"release family {src_start}-{src_stop}: {len(panels)} panels exceed cap {max_panels}"
                    )
            updated.append(family)
            continue
        panels = family["panels"]
        src_start, src_stop = int(family["start"]), int(family["stop"])
        lo, hi = max(c_start, src_start), min(c_stop, src_stop)
        if lo >= hi or not np.any(changed_mask[:, lo - c_start : hi - c_start]):
            updated.append(family)
            continue

        sub_before = entry_before[:, lo - c_start : hi - c_start]
        sub_after = entry_after[:, lo - c_start : hi - c_start]
        sub_key = _row_multiset(sub_before)
        clipped = [
            np.asarray(value, dtype=np.int32)[:, lo - src_start : hi - src_start] for value in panels
        ]
        clipped_same = [_row_multiset(item) == sub_key for item in clipped]
        if not any(clipped_same):
            updated.append(family)
            continue

        changed_rows = [r for r in range(len(sub_before)) if np.any(sub_before[r] != sub_after[r])]
        full_counts = Counter(row.tobytes() for row in sub_before)
        if any(full_counts[sub_before[r].tobytes()] > 1 for r in changed_rows):
            updated.append(family)
            continue

        changed_cols = {r: np.flatnonzero(sub_before[r] != sub_after[r]) for r in changed_rows}
        cuts_before, intervals_before, bad_before = continuity(clipped)
        rebound = _rebind_family(
            panels,
            clipped,
            sub_before,
            sub_after,
            sub_key,
            changed_rows,
            changed_cols,
            lo,
            src_start,
            cuts_before,
            intervals_before,
            bad_before,
            same_k=len({len(item) for item in clipped}) == 1,
            clipped_same=clipped_same,
        )
        updated.append(family if rebound is None else family.updated(panels=rebound))
    return tuple(updated)


_MIX_CHUNK_BYTES = 64 << 20


def _shares_likelihood_memory(gl: np.ndarray, likelihoods: Any) -> bool:
    """True when ``gl`` may alias ``likelihoods`` or a backing array inside a view wrapper."""
    seen: set[int] = set()
    cur: Any = likelihoods
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, np.ndarray):
            return bool(np.shares_memory(gl, cur))
        override_gl = getattr(cur, "override_gl", None)
        if isinstance(override_gl, np.ndarray) and np.shares_memory(gl, override_gl):
            return True
        if isinstance(cur, CodedLikelihoods) or type(cur).__name__ == "LikelihoodWindows":
            return False
        if hasattr(cur, "source"):
            cur = cur.source
            continue
        if hasattr(cur, "base"):
            cur = cur.base
            continue
        return True
    return False


def _ensure_private_gl(gl: np.ndarray, source_likelihoods: Any) -> np.ndarray:
    """Return a writable, C-contiguous, unaliased float64[N, L, 3] copy only when ``gl`` cannot be edited in place."""
    if (
        gl.dtype != np.float64
        or not gl.flags.c_contiguous
        or not gl.flags.writeable
        or not gl.flags.owndata
        or _shares_likelihood_memory(gl, source_likelihoods)
    ):
        return np.array(gl, dtype=np.float64, copy=True, order="C")
    return gl


def _mix_gl_in_place(
    gl: np.ndarray,
    law: np.ndarray,
    outlier_rate: float,
    allele_misread: float,
    *,
    chunk_bytes: int = _MIX_CHUNK_BYTES,
) -> None:
    """Mix ``gl`` float64[N, L, 3] in place with cohort background in bounded chunks (32 B/cell transient scratch)."""
    if not 0.0 <= float(outlier_rate) < 1.0:
        raise ValueError(f"an outlier rate is in [0, 1): {outlier_rate}")
    n_samples, n_sites, _ = gl.shape
    if n_samples == 0 or n_sites == 0:
        return
    budget = max(32, int(chunk_bytes))
    row_bytes = n_sites * 32  # bg float64 (8 B) + mixed float64[3] (24 B)
    row_step = max(1, min(n_samples, budget // row_bytes))
    site_step = n_sites if row_bytes <= budget else max(1, budget // (32 * row_step))
    for r0 in range(0, n_samples, row_step):
        r1 = min(n_samples, r0 + row_step)
        for c0 in range(0, n_sites, site_step):
            c1 = min(n_sites, c0 + site_step)
            gl_sub = gl[r0:r1, c0:c1]
            bg_sub = background_likelihoods(gl_sub, law[r0:r1, c0:c1])
            gl[r0:r1, c0:c1] = mix_likelihoods(gl_sub, bg_sub, outlier_rate, allele_misread)
            del bg_sub


def gap_gather_bytes(samples: int, components: Sequence[FounderComponent], prepared: Sequence[PreparedPanel]) -> int:
    """Reserve the largest simultaneous private component gather for the final exchange task."""
    # Exchanges may change multiplicities before the refit. A single row or
    # block cannot need a gap solve. Active components release gl/obs/law in
    # sequence. The already resident assembly scoring view is not a new gather.
    largest = max(
        (sum(int(panel.sites) for panel in prepared[c.start:c.stop])
         for c in components if c.blocks >= 2 and c.founders >= 2),
        default=0,
    )
    cells = int(samples) * largest
    # Three float64 GLs, one observed bool and two float64 cohort entries per
    # cell. np.take can buffer a cohort projection. Mixing uses separate chunks.
    return 41 * cells + max(16 * cells, min(32 * cells, _MIX_CHUNK_BYTES))


def gap_refit_components(
    components: Sequence[FounderComponent],
    prepared: Sequence[PreparedPanel],
    exchange: Mapping[str, Any] | None,
    alternatives: Sequence[ReleaseFamily],
    genetic_map: ChromosomeGeneticMap,
    source: GapRefitSource | GapEvidence,
    *,
    parameters: GapRefitParameters = GapRefitParameters(),
    reverse: bool = False,
    team: Any = None,
    scratch: str | None = None,
) -> tuple[tuple[FounderComponent, ...], dict[str, Any], tuple[ReleaseFamily, ...]]:
    """Run cavity-zipper gap refit on final assembly components after diplotype/site/tail exchange.

    Appends new prepared rows (``donor = -1``) to the exchange record only for unmasked cells
    whose alleles changed, updates ``component.rows`` to point to them, preserves ``tail_origin``
    and earlier exchange entries, and rebinds matching ``release_alternatives`` panels.
    """
    base_exchange = dict(empty_exchange(components) if exchange is None else exchange)
    mults = [component_multiplicity(c.rows) for c in components]
    has_work = any(
        int(c.blocks) >= 2 and int(c.founders) >= 1 and bool(np.any(m >= 2))
        for c, m in zip(components, mults, strict=True)
    )
    if not has_work:
        base_exchange["report"] = dict(
            base_exchange.get("report") or {},
            gap_refit=dict(
                unmasked_cells=0,
                unmasked_blocks=0,
                nondrop_passed_cells=0,
                nondrop_passed_blocks=0,
                recovered_cells=0,
                recovered_blocks=0,
                called_alleles=0,
                appended_rows=0,
                skipped_panel_cap=0,
                components=[],
            ),
        )
        return tuple(components), base_exchange, tuple(alternatives)

    gap_ev: GapEvidence | None = open_gap_evidence(source) if isinstance(source, GapRefitSource) else source
    ev_pos: np.ndarray | None = np.asarray(gap_ev.positions, dtype=np.int64)
    outlier_rate = float(gap_ev.outlier_rate)
    allele_misread = float(gap_ev.allele_misread)
    redraw_rate = float(gap_ev.redraw_rate)
    unknown_mass = float(gap_ev.unknown_mass)
    search_alleles_reversed = bool(gap_ev.search_alleles_reversed)
    last_work_idx = max(
        i
        for i, (c, m) in enumerate(zip(components, mults, strict=True))
        if int(c.blocks) >= 2 and int(c.founders) >= 1 and bool(np.any(m >= 2))
    )
    current_prepared = list(apply_exchange(prepared, base_exchange))
    rows_out = list(exchange_rows(base_exchange))
    raw_origins = base_exchange.get("tail_origin")
    tail_origins = None if raw_origins is None else list(raw_origins)
    active_alternatives = list(alternatives)
    alts_sorted_sweep = bool(active_alternatives) and all(
        int(components[i].start) <= int(components[i + 1].start) for i in range(len(components) - 1)
    )
    if alts_sorted_sweep:
        alt_spans = [(int(f["start"]), int(f["stop"])) for f in active_alternatives]
        alt_order = sorted(range(len(active_alternatives)), key=lambda i: (alt_spans[i][0], i))
        alt_ptr = 0
        alt_active: list[int] = []

    updated_components: list[FounderComponent] = []
    comp_reports: list[dict[str, Any]] = []
    total_unmasked_cells = 0
    total_unmasked_blocks = 0
    total_nondrop_cells = 0
    total_nondrop_blocks = 0
    total_recovered_cells = 0
    total_recovered_blocks = 0
    total_called = 0
    total_appended = 0
    total_skipped_panel_cap = 0
    total_relapse_exhausted = 0

    wall_start, cpu_start = perf_counter(), process_time()
    for number, (component, mult) in enumerate(zip(components, mults, strict=True)):
        if int(component.blocks) < 2 or int(component.founders) < 1 or not np.any(mult >= 2):
            updated_components.append(component)
            comp_reports.append(
                dict(
                    component=int(number),
                    founders=int(component.founders),
                    blocks=int(component.blocks),
                    iterations=0,
                    unmasked_cells=0,
                    unmasked_blocks=0,
                    nondrop_passed_cells=0,
                    nondrop_passed_blocks=0,
                    recovered_cells=0,
                    recovered_blocks=0,
                    called_alleles=0,
                    appended_rows=0,
                )
            )
            continue

        assert gap_ev is not None and ev_pos is not None
        panels = current_prepared[component.start : component.stop]
        h_inf, h_rel, kept, starts, stops, positions = _component_arrays(component, panels)
        if panels and all(
            int(panels[i].site_start) + int(panels[i].sites) == int(panels[i + 1].site_start)
            for i in range(len(panels) - 1)
        ):
            s0 = int(panels[0].site_start)
            cols = np.arange(s0, s0 + len(positions), dtype=np.int64)
        else:
            cols = np.concatenate(
                [np.arange(int(p.site_start), int(p.site_start) + int(p.sites), dtype=np.int64) for p in panels]
            )
        if (
            len(cols) != len(positions)
            or (len(cols) > 0 and (int(cols.min()) < 0 or int(cols.max()) >= len(ev_pos)))
            or not np.array_equal(ev_pos[cols], positions)
        ):
            cols = np.searchsorted(ev_pos, positions)
            if np.any(cols >= len(ev_pos)) or not np.array_equal(ev_pos[np.minimum(cols, len(ev_pos) - 1)], positions):
                raise InvariantError("gap refit component sites are missing from the founder evidence record")

        gl = gather_likelihoods(gap_ev.likelihoods, cols)
        if gl.shape[0] == 0:
            if number == last_work_idx:
                gap_ev = None
                ev_pos = None
            updated_components.append(component)
            comp_reports.append(
                dict(
                    component=int(number),
                    founders=int(component.founders),
                    blocks=int(component.blocks),
                    iterations=0,
                    unmasked_cells=0,
                    unmasked_blocks=0,
                    nondrop_passed_cells=0,
                    nondrop_passed_blocks=0,
                    recovered_cells=0,
                    recovered_blocks=0,
                    called_alleles=0,
                    appended_rows=0,
                )
            )
            continue
        if outlier_rate > 0.0 or allele_misread > 0.0:
            gl = _ensure_private_gl(gl, gap_ev.likelihoods)
        obs = np.ascontiguousarray(gather_observed(gap_ev.observed, cols), dtype=np.bool_)
        obs &= kept[None, :]
        src_coh = gap_ev.loo_frequencies
        if (
            isinstance(src_coh, np.ndarray)
            and src_coh.ndim == 3
            and src_coh.shape[0] == gl.shape[0]
            and src_coh.shape[2] == 2
        ):
            law = np.empty((*gl.shape[:2], 2), dtype=np.float64)
            if src_coh.dtype == np.float64:
                np.take(src_coh, cols, axis=1, out=law)
            else:
                for n_idx in range(gl.shape[0]):
                    law[n_idx] = src_coh[n_idx, cols]
        else:
            raw_coh = None if src_coh is None else np.asarray(src_coh[:, cols], dtype=np.float64)
            law = cohort_law(raw_coh, gl.shape[:2], copy=False)
        del src_coh
        # Release GapEvidence once the final active component has gathered its arrays (frees source before solving).
        if number == last_work_idx:
            gap_ev = None
            ev_pos = None
        scope = nullcontext() if team is None else team.scope()

        def _claim(max_threads: int | None = None) -> int:
            if team is None:
                return int(numba.get_num_threads())
            cores = int(team.cores)
            cap = cores if max_threads is None else min(cores, max(1, int(max_threads)))
            target = max(1, min(cap, int(numba.config.NUMBA_NUM_THREADS)))
            numba.set_num_threads(target)
            return target

        with scope:
            if outlier_rate > 0.0 or allele_misread > 0.0:
                _mix_gl_in_place(gl, law, outlier_rate, allele_misread)
            site_morgans = (
                np.asarray(genetic_map.interval_morgans(positions[0], positions), dtype=np.float64)
                if len(positions)
                else np.empty(0, dtype=np.float64)
            )
            intervals_morgans = endpoint_midpoint_intervals(site_morgans, starts, stops)
            result = gap_refit_component(
                h_inf,
                h_rel,
                mult,
                gl,
                obs,
                law,
                starts,
                stops,
                intervals_morgans,
                redraw_rate,
                unknown_mass,
                parameters,
                reverse=reverse,
                search_alleles_reversed=search_alleles_reversed,
                claim_threads=_claim,
                site_morgans=site_morgans,
                owns_gl=True,
                owns_cohort=True,
                scratch=scratch_arrays(scratch),
            )
        del gl, obs, law

        n_unm_cells = int(np.count_nonzero(result.unmasked))
        n_unm_blocks = int(np.count_nonzero(np.any(result.unmasked, axis=0)))
        nondrop_mask = result.unmasked & result.nondrop_passed
        n_nd_cells = int(np.count_nonzero(nondrop_mask))
        n_nd_blocks = int(np.count_nonzero(np.any(nondrop_mask, axis=0)))
        rec_mask = result.recovered
        n_rec_cells = int(np.count_nonzero(rec_mask))
        n_rec_blocks = int(np.count_nonzero(np.any(rec_mask, axis=0)))
        n_cal = int(result.called_counts.sum())
        n_app = 0
        new_rows = np.array(component.rows, dtype=np.int32, copy=True)

        if n_unm_cells:
            for b_local in np.flatnonzero(np.any(result.unmasked, axis=0)):
                g_block = int(component.start) + int(b_local)
                lo, hi = int(starts[b_local]), int(stops[b_local])
                panel = current_prepared[g_block]
                base_rows = panel.rows
                block_adds: list[tuple[int, int, int, int, np.ndarray, np.ndarray]] = []
                for r in np.flatnonzero(result.unmasked[:, b_local]):
                    src = int(new_rows[r, b_local])
                    new_calls = np.where(panel.kept, result.calls[r, lo:hi], -1).astype(np.int8)
                    if np.array_equal(panel.released[src], new_calls) and np.array_equal(
                        panel.inference[src], new_calls
                    ):
                        continue
                    new_idx = base_rows + len(block_adds)
                    block_adds.append((src, 0, panel.sites, -1, new_calls, new_calls))
                    rows_out.append((g_block, src, 0, panel.sites, -1, new_calls, new_calls))
                    new_rows[r, b_local] = new_idx
                    n_app += 1
                if block_adds:
                    current_prepared[g_block] = _append_panel_rows(panel, block_adds)

        cap_skips = [0]
        if n_app:
            origin = None if tail_origins is None or number >= len(tail_origins) else tail_origins[number]
            if alts_sorted_sweep:
                c_start, c_stop = int(component.start), int(component.stop)
                while alt_ptr < len(alt_order) and alt_spans[alt_order[alt_ptr]][0] < c_stop:
                    idx_a = alt_order[alt_ptr]
                    if alt_spans[idx_a][1] > c_start:
                        alt_active.append(idx_a)
                    alt_ptr += 1
                alt_active = [idx_a for idx_a in alt_active if alt_spans[idx_a][1] > c_start]
                if alt_active:
                    rebound_slice = _rebind_release_alternatives(
                        [active_alternatives[idx_a] for idx_a in alt_active],
                        component,
                        component.rows,
                        new_rows,
                        origin,
                        skipped_panel_cap=cap_skips,
                    )
                    for idx_a, fam in zip(alt_active, rebound_slice, strict=True):
                        active_alternatives[idx_a] = fam
            elif active_alternatives:
                active_alternatives = list(
                    _rebind_release_alternatives(
                        active_alternatives,
                        component,
                        component.rows,
                        new_rows,
                        origin,
                        skipped_panel_cap=cap_skips,
                    )
                )
            new_rows_canon, row_order = tie_orders.canonical_rows(new_rows)
            if tail_origins is not None and number < len(tail_origins) and tail_origins[number] is not None:
                tail_origins[number] = np.ascontiguousarray(np.asarray(tail_origins[number])[row_order])
            updated_components.append(replace(component, rows=np.ascontiguousarray(new_rows_canon, dtype=np.int32)))
        else:
            updated_components.append(component)

        total_unmasked_cells += n_unm_cells
        total_unmasked_blocks += n_unm_blocks
        total_nondrop_cells += n_nd_cells
        total_nondrop_blocks += n_nd_blocks
        total_recovered_cells += n_rec_cells
        total_recovered_blocks += n_rec_blocks
        total_called += n_cal
        total_appended += n_app
        total_skipped_panel_cap += cap_skips[0]
        if result.relapse_budget_exhausted:
            total_relapse_exhausted += 1
        comp_reports.append(
            dict(
                component=int(number),
                founders=int(component.founders),
                blocks=int(component.blocks),
                iterations=int(result.iterations),
                unmasked_cells=n_unm_cells,
                unmasked_blocks=n_unm_blocks,
                nondrop_passed_cells=n_nd_cells,
                nondrop_passed_blocks=n_nd_blocks,
                recovered_cells=n_rec_cells,
                recovered_blocks=n_rec_blocks,
                called_alleles=n_cal,
                appended_rows=n_app,
                **({"skipped_panel_cap": cap_skips[0]} if cap_skips[0] else {}),
                **({"relapse_budget_exhausted": True} if result.relapse_budget_exhausted else {}),
            )
        )

    wall = perf_counter() - wall_start
    cpu = process_time() - cpu_start
    gap_report = dict(
        unmasked_cells=total_unmasked_cells,
        unmasked_blocks=total_unmasked_blocks,
        nondrop_passed_cells=total_nondrop_cells,
        nondrop_passed_blocks=total_nondrop_blocks,
        recovered_cells=total_recovered_cells,
        recovered_blocks=total_recovered_blocks,
        called_alleles=total_called,
        appended_rows=total_appended,
        skipped_panel_cap=total_skipped_panel_cap,
        **({"relapse_budget_exhausted": total_relapse_exhausted} if total_relapse_exhausted else {}),
        wall_seconds=wall,
        cpu_seconds=cpu,
        components=comp_reports,
    )
    if total_unmasked_cells or total_appended or total_relapse_exhausted:
        exh_note = f", {total_relapse_exhausted} relapse-budget rollback" if total_relapse_exhausted else ""
        record_diagnostic(
            f"gap refit: {total_unmasked_cells} unmasked cells ({total_unmasked_blocks} blocks), "
            f"{total_nondrop_cells} nondrop-passed ({total_nondrop_blocks} blocks), "
            f"{total_recovered_cells} 1-carrier recovered ({total_recovered_blocks} blocks, "
            f"{total_called} calls, {total_appended} rows appended{exh_note}); "
            f"{wall:.1f} s wall, {cpu:.1f} s CPU"
        )

    if total_appended:
        new_exchange = encode_exchange(rows_out)
        if tail_origins is not None:
            new_exchange["tail_origin"] = tail_origins
        new_exchange["report"] = dict(base_exchange.get("report") or {}, gap_refit=gap_report)
    else:
        new_exchange = dict(base_exchange)
        new_exchange["report"] = dict(base_exchange.get("report") or {}, gap_refit=gap_report)
    return tuple(updated_components), new_exchange, tuple(active_alternatives)
