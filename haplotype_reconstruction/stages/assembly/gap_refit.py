"""Run post-exchange cavity-zipper unmasking and 1-carrier gap refit on final assembly components.

Owns: loading founder-view evidence for the contig, building component arrays from the post-exchange
prepared panels, running ``science.assembly.alleles.gap_refit.gap_refit_component`` on each component,
appending gap-refit prepared rows to the product's exchange record (``donor = -1``), and rebinding
matching ``release_alternatives`` panels so exact continuity/content release masks remain intact.
Science decides every unmask and allele call; nothing here estimates an allele.
Method: docs/methods/assembly.md#gap-refit.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from time import perf_counter, process_time
from typing import Any

import numpy as np

from haplotype_reconstruction.contracts.assembly import ReleaseFamily
from haplotype_reconstruction.contracts.genetic_map import ChromosomeGeneticMap
from haplotype_reconstruction.contracts.likelihoods import CodedLikelihoods, gather_likelihoods
from haplotype_reconstruction.contracts.observations import PairArray, gather_observed
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.engine.records import record_diagnostic
from haplotype_reconstruction.science.assembly.alleles.cavity import endpoint_midpoint_intervals
from haplotype_reconstruction.science.assembly.alleles.gap_refit import (
    component_multiplicity,
    gap_refit_component,
)
from haplotype_reconstruction.science.assembly.exchange import with_exchange_row
from haplotype_reconstruction.science.assembly.parameters import GapRefitParameters
from haplotype_reconstruction.science.assembly.release import continuity
from haplotype_reconstruction.science.shared.misfit import cohort_law
from haplotype_reconstruction.science.shared.observation import background_likelihoods, mix_likelihoods
from haplotype_reconstruction.science.shared.parameters import COPYING_RATE

from .exchange import apply_exchange, empty_exchange, encode_exchange, exchange_rows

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


def _rebind_family_same_k(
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
) -> tuple[np.ndarray, ...] | None:
    """Rebind every equal-K panel in one family, preserving exact continuity (cuts, intervals, bad)."""
    width = sub_before.shape[1]
    bad_set = set(bad_before)
    edges = (0, *cuts_before, width)
    col_segment: dict[int, tuple[int, int]] = {}
    for seg_lo, seg_hi in zip(edges[:-1], edges[1:], strict=True):
        if seg_lo not in bad_set:
            for col in range(seg_lo, seg_hi):
                col_segment[col] = (seg_lo, seg_hi)

    zone_cache: dict[int, tuple[int, ...]] = {}

    def _zone_anchors(j: int) -> tuple[int, ...]:
        cached = zone_cache.get(j)
        if cached is not None:
            return cached
        if any(a <= j < b for a, b in intervals_before):
            result: tuple[int, ...] = ()
        else:
            z_lo = max((b for _, b in intervals_before if b <= j), default=0)
            z_hi = min((a for a, _ in intervals_before if a > j), default=width)
            result = tuple(c for c in range(z_lo, z_hi) if c not in bad_set)
        zone_cache[j] = result
        return result

    before_seg_maps: dict[tuple[int, int], dict[bytes, int]] = {}
    before_zone_maps: dict[tuple[int, ...], tuple[list[bytes], dict[bytes, int]]] = {}
    new_panels: list[np.ndarray] = []

    for value, sub in zip(panels, clipped, strict=True):
        arr = np.array(value, dtype=np.int32, copy=True)
        if _row_multiset(sub) == sub_key:
            sub_unique = _unique_row_map(sub)
            for e_r in changed_rows:
                p_r = sub_unique.get(sub_before[e_r].tobytes())
                if p_r is None:
                    return None
                for j in changed_cols[e_r]:
                    arr[p_r, lo - src_start + int(j)] = sub_after[e_r, int(j)]
            new_panels.append(arr)
            continue

        sub_seg_maps: dict[tuple[int, int], dict[bytes, int]] = {}
        sub_zone_maps: dict[tuple[int, ...], dict[bytes, int] | None] = {}
        written: set[tuple[int, int]] = set()

        for e_r in changed_rows:
            for j_raw in changed_cols[e_r]:
                j = int(j_raw)
                p_r: int | None = None
                if j not in bad_set:
                    seg = col_segment[j]
                    b_map = before_seg_maps.get(seg)
                    if b_map is None:
                        b_map = _unique_row_map(sub_before[:, seg[0] : seg[1]])
                        before_seg_maps[seg] = b_map
                    key = sub_before[e_r, seg[0] : seg[1]].tobytes()
                    if key in b_map:
                        s_map = sub_seg_maps.get(seg)
                        if s_map is None:
                            s_map = _unique_row_map(sub[:, seg[0] : seg[1]])
                            sub_seg_maps[seg] = s_map
                        p_r = s_map.get(key)
                if p_r is None:
                    z_cols = _zone_anchors(j)
                    if z_cols:
                        if z_cols not in before_zone_maps:
                            z_before = sub_before[:, z_cols]
                            before_zone_maps[z_cols] = (_row_multiset(z_before), _unique_row_map(z_before))
                        b_multi, b_map = before_zone_maps[z_cols]
                        if z_cols not in sub_zone_maps:
                            z_sub = sub[:, z_cols]
                            sub_zone_maps[z_cols] = _unique_row_map(z_sub) if _row_multiset(z_sub) == b_multi else None
                        s_map_z = sub_zone_maps[z_cols]
                        if s_map_z is not None:
                            key = sub_before[e_r, z_cols].tobytes()
                            if key in b_map:
                                p_r = s_map_z.get(key)
                if p_r is None or (p_r, j) in written:
                    return None
                if j not in bad_set:
                    if int(sub[p_r, j]) != int(sub_before[e_r, j]):
                        return None
                    arr[p_r, lo - src_start + j] = sub_after[e_r, j]
                    written.add((p_r, j))
                elif int(sub[p_r, j]) == int(sub_before[e_r, j]):
                    arr[p_r, lo - src_start + j] = sub_after[e_r, j]
                    written.add((p_r, j))
        new_panels.append(arr)

    new_clipped = [arr[:, lo - src_start : lo - src_start + width] for arr in new_panels]
    if continuity(new_clipped) != (cuts_before, intervals_before, bad_before):
        return None
    new_key = _row_multiset(sub_after)
    if not any(_row_multiset(nc) == new_key for nc in new_clipped):
        return None
    return tuple(new_panels)


def _rebind_family_unequal_k(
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
) -> tuple[np.ndarray, ...] | None:
    """Rebind every unequal-K panel via exact unique full or contiguous segment paths."""
    width = sub_before.shape[1]
    before_seg_maps: dict[tuple[int, int], dict[bytes, int]] = {}
    new_panels: list[np.ndarray] = []

    for value, sub in zip(panels, clipped, strict=True):
        arr = np.array(value, dtype=np.int32, copy=True)
        if _row_multiset(sub) == sub_key:
            sub_unique = _unique_row_map(sub)
            for e_r in changed_rows:
                p_r = sub_unique.get(sub_before[e_r].tobytes())
                if p_r is None:
                    return None
                for j in changed_cols[e_r]:
                    arr[p_r, lo - src_start + int(j)] = sub_after[e_r, int(j)]
            new_panels.append(arr)
            continue

        sub_full_counts = Counter(row.tobytes() for row in sub)
        sub_unique_full = _unique_row_map(sub)
        sub_seg_maps: dict[tuple[int, int], dict[bytes, int]] = {}
        written: set[tuple[int, int]] = set()

        for e_r in changed_rows:
            full_key = sub_before[e_r].tobytes()
            if sub_full_counts[full_key] > 1:
                return None
            if full_key in sub_unique_full:
                p_r = sub_unique_full[full_key]
                for j_raw in changed_cols[e_r]:
                    j = int(j_raw)
                    if (p_r, j) in written or int(sub[p_r, j]) != int(sub_before[e_r, j]):
                        return None
                    arr[p_r, lo - src_start + j] = sub_after[e_r, j]
                    written.add((p_r, j))
                continue

            for j_raw in changed_cols[e_r]:
                j = int(j_raw)
                candidates: list[int] = []
                for p_r in range(len(sub)):
                    if int(sub[p_r, j]) != int(sub_before[e_r, j]):
                        continue
                    a = j
                    while a > 0 and int(sub[p_r, a - 1]) == int(sub_before[e_r, a - 1]):
                        a -= 1
                    b = j + 1
                    while b < width and int(sub[p_r, b]) == int(sub_before[e_r, b]):
                        b += 1
                    seg = (a, b)
                    b_map = before_seg_maps.get(seg)
                    if b_map is None:
                        b_map = _unique_row_map(sub_before[:, a:b])
                        before_seg_maps[seg] = b_map
                    seg_key = sub_before[e_r, a:b].tobytes()
                    if seg_key not in b_map:
                        continue
                    s_map = sub_seg_maps.get(seg)
                    if s_map is None:
                        s_map = _unique_row_map(sub[:, a:b])
                        sub_seg_maps[seg] = s_map
                    if seg_key in s_map:
                        candidates.append(p_r)
                if len(candidates) != 1:
                    return None
                p_r = candidates[0]
                if (p_r, j) in written:
                    return None
                arr[p_r, lo - src_start + j] = sub_after[e_r, j]
                written.add((p_r, j))
        new_panels.append(arr)

    new_clipped = [arr[:, lo - src_start : lo - src_start + width] for arr in new_panels]
    if continuity(new_clipped) != (cuts_before, intervals_before, bad_before):
        return None
    new_key = _row_multiset(sub_after)
    if not any(_row_multiset(nc) == new_key for nc in new_clipped):
        return None
    # Verify multiplicity agreement on every touched column (never fabricate disagreement on innocent partners)
    # and preserve every originally unique shared full path.
    touched_cols = np.flatnonzero(np.any(sub_before != sub_after, axis=0))
    for j_raw in touched_cols:
        j = int(j_raw)
        m_before = [Counter(s[:, j].tolist()) for s in clipped]
        m_after = [Counter(s[:, j].tolist()) for s in new_clipped]
        for old_id in set(sub_before[:, j].tolist()):
            agreed_before = len({c[old_id] for c in m_before}) == 1
            agreed_after = len({c[old_id] for c in m_after}) == 1
            if agreed_before != agreed_after:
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
    updated: list[ReleaseFamily] = []
    for family in alternatives:
        panels = family.get("panels")
        if not panels:
            updated.append(family)
            continue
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
        if not any(_row_multiset(item) == sub_key for item in clipped):
            updated.append(family)
            continue

        changed_rows = [r for r in range(len(sub_before)) if np.any(sub_before[r] != sub_after[r])]
        full_counts = Counter(row.tobytes() for row in sub_before)
        if any(full_counts[sub_before[r].tobytes()] > 1 for r in changed_rows):
            updated.append(family)
            continue

        changed_cols = {r: np.flatnonzero(sub_before[r] != sub_after[r]) for r in changed_rows}
        cuts_before, intervals_before, bad_before = continuity(clipped)
        if len({len(item) for item in clipped}) == 1:
            rebound = _rebind_family_same_k(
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
            )
        else:
            rebound = _rebind_family_unequal_k(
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
            )
        updated.append(family if rebound is None else family.updated(panels=rebound))
    return tuple(updated)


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
                components=[],
            ),
        )
        return tuple(components), base_exchange, tuple(alternatives)

    gap_ev = open_gap_evidence(source) if isinstance(source, GapRefitSource) else source
    ev_pos = np.asarray(gap_ev.positions, dtype=np.int64)
    current_prepared = list(apply_exchange(prepared, base_exchange))
    rows_out = list(exchange_rows(base_exchange))
    tail_origins = base_exchange.get("tail_origin")
    active_alternatives = tuple(alternatives)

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

        panels = current_prepared[component.start : component.stop]
        h_inf, h_rel, kept, starts, stops, positions = _component_arrays(component, panels)
        cols = np.searchsorted(ev_pos, positions)
        if np.any(cols >= len(ev_pos)) or not np.array_equal(ev_pos[np.minimum(cols, len(ev_pos) - 1)], positions):
            raise InvariantError("gap refit component sites are missing from the founder evidence record")

        gl = gather_likelihoods(gap_ev.likelihoods, cols)
        if gl.shape[0] == 0:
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
        if gap_ev.outlier_rate > 0.0 or gap_ev.allele_misread > 0.0:
            bg = background_likelihoods(gl, law)
            gl = mix_likelihoods(gl, bg, gap_ev.outlier_rate, gap_ev.allele_misread)
            del bg
        site_morgans = (
            np.asarray(genetic_map.interval_morgans(positions[0], positions), dtype=np.float64)
            if len(positions)
            else np.empty(0, dtype=np.float64)
        )
        intervals_morgans = endpoint_midpoint_intervals(site_morgans, starts, stops)

        scope = nullcontext() if team is None else team.scope(max(1, min(int(team.cores), int(gl.shape[0]))))
        with scope:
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
                gap_ev.redraw_rate,
                gap_ev.unknown_mass,
                parameters,
                reverse=reverse,
                search_alleles_reversed=gap_ev.search_alleles_reversed,
                site_morgans=site_morgans,
                owns_gl=True,
                owns_cohort=True,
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
                for r in np.flatnonzero(result.unmasked[:, b_local]):
                    panel = current_prepared[g_block]
                    src = int(new_rows[r, b_local])
                    new_calls = np.where(panel.kept, result.calls[r, lo:hi], -1).astype(np.int8)
                    if np.array_equal(panel.released[src], new_calls) and np.array_equal(
                        panel.inference[src], new_calls
                    ):
                        continue
                    new_idx = panel.rows
                    current_prepared[g_block] = with_exchange_row(panel, src, 0, panel.sites, new_calls, new_calls)
                    rows_out.append((g_block, src, 0, panel.sites, -1, new_calls, new_calls))
                    new_rows[r, b_local] = new_idx
                    n_app += 1

        if n_app:
            origin = None if tail_origins is None or number >= len(tail_origins) else tail_origins[number]
            active_alternatives = _rebind_release_alternatives(
                active_alternatives, component, component.rows, new_rows, origin
            )
            updated_components.append(replace(component, rows=np.ascontiguousarray(new_rows, dtype=np.int32)))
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
        wall_seconds=wall,
        cpu_seconds=cpu,
        components=comp_reports,
    )
    if total_unmasked_cells or total_appended:
        record_diagnostic(
            f"gap refit: {total_unmasked_cells} unmasked cells ({total_unmasked_blocks} blocks), "
            f"{total_nondrop_cells} nondrop-passed ({total_nondrop_blocks} blocks), "
            f"{total_recovered_cells} 1-carrier recovered ({total_recovered_blocks} blocks, "
            f"{total_called} calls, {total_appended} rows appended); "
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
    return tuple(updated_components), new_exchange, active_alternatives
