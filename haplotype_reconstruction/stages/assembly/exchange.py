"""Run diplotype and site exchanges on the refined components of a final assembly and keep their record.

Owns: execution of science.assembly.exchange on each component of the final role's last level (the refinement
workspace and engine that score a panel exactly), the ordinary refinement fit that follows a pass with
commitments, the component's equal-F family after it, and the product's exchange record (prepared rows appended
after completion). Science decides every move; nothing here estimates an allele.
Method: docs/methods/founder_refinement.md#diplotype-exchange.

A component runs a diplotype pass and then a site pass, each committing one move per round until none passes.
Every accepted move is validated against retained release families (falling back to the longest retained-safe
prefix when a multi-move pass touches a retained span). After either pass commits, the component gets the
ordinary fixed-K fit of its level (SweepEngine.converge, with the polish when the run's refinement has one)
before publication. A failed polish restores the snapshot, including all equally scoring families.
Retry a geometrically shorter prefix when there is more than one commitment. A prefix can
publish only after the same convergence, graded-score and release-family checks (D05-04).

Components are worked one after the other inside one task: every final assembly seen so far has exactly one
component per contig (119 of 119 contigs of the 4.21 development roots), and each component's kernels use the
task's whole team.
"""

from __future__ import annotations

import hashlib
import heapq
import struct
import sys
import threading
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any
from weakref import WeakSet

import numpy as np
from numba.typed import List

from haplotype_reconstruction.contracts.assembly import ReleaseFamily
from haplotype_reconstruction.contracts.panels import FounderComponent, PreparedPanel
from haplotype_reconstruction.core.errors import InvariantError
from haplotype_reconstruction.engine.records import record_diagnostic
from haplotype_reconstruction.science.assembly import orders
from haplotype_reconstruction.science.assembly.exchange import (
    LEAF_ROW_CAPACITY,
    exchange_pass,
    offers_site_exchange,
    site_exchange_pass,
    window_build_checkpoints,
    window_score_interval_edit,
    window_score_suffix_swaps,
)
from haplotype_reconstruction.science.assembly.parameters import EXCHANGE_COMPONENT_MAX_PASSES
from haplotype_reconstruction.science.assembly.prepared import scoring_alleles
from haplotype_reconstruction.science.assembly.refinement.component_workspace import (
    ComponentWorkspace,
    coded_leaf,
    component_evidence,
    frozen,
    map_hazards,
)
from haplotype_reconstruction.science.assembly.refinement.costs import component_store_bytes
from haplotype_reconstruction.science.assembly.refinement.count import _terminal_family
from haplotype_reconstruction.science.assembly.refinement.fit import SweepEngine
from haplotype_reconstruction.science.assembly.refinement.objective import score_panel, selected_alleles
from haplotype_reconstruction.science.assembly.refinement.parameters import (
    ACCEPTANCE_GAIN_FLOOR,
    DEFAULT_GENOTYPE_ERROR,
    PAIR_TABLE_BYTES,
)
from haplotype_reconstruction.science.assembly.refinement.reductions import panel_objective
from haplotype_reconstruction.science.assembly.refinement.run import MacroContext, RefinementSettings
from haplotype_reconstruction.science.assembly.refinement.window import (
    RESIDENT_BYTES,
    _fill_partial,
    map_normalisers,
    resident_bytes,
    window_sites,
)
from haplotype_reconstruction.science.assembly.refinement.work_limit import WindowWorkLimit
from haplotype_reconstruction.science.assembly.refinement.workspace import sample_ranges, sample_threads
from haplotype_reconstruction.store.mapped import scratch_arrays

from .storage import Windows

SCHEMA = 5
# The reason of an equal-F family of one fixed-K fit (count._terminal_family); such a family describes the panel
# it was computed on and is replaced when the exchange changes that panel.
_EQUAL_F = "same_k_equal_F"


def _windows(evidence, kept, partial, hazards):
    samples, sites = evidence.shape[:2]
    resident = resident_bytes(samples, sites, int(partial.sum())) <= RESIDENT_BYTES
    return Windows(evidence, kept, partial, hazards, resident=resident, capacity=window_sites(samples))


def _workspace(panels, latent, evidence, settings: RefinementSettings, *, windows_factory=_windows) -> ComponentWorkspace:
    config = settings.config
    return ComponentWorkspace(
        tuple(panels),
        evidence,
        surrogate_one_bin_morgans=config.surrogate_one_bin_morgans,
        surrogate_max_bins_per_block=config.surrogate_max_bins_per_block,
        genetic_map=settings.genetic_map,
        genotype_error=config.genotype_error,
        reset_rate=config.reset_rate,
        map_probability_floor=config.map_probability_floor,
        windows_factory=windows_factory,
        latent=None if all(item is None for item in latent) else tuple(latent),
        search_alleles_reversed=settings.search_alleles_reversed,
        corrected=settings.corrected,
    )


def has_candidates(component: FounderComponent, panels: Sequence[PreparedPanel]) -> bool:
    """Whether the component can offer a diplotype or site exchange."""
    if not panels:
        return False
    founders = int(component.founders)
    return founders >= 3 or offers_site_exchange(
        founders, sum(np.count_nonzero(panel.kept & np.any(panel.inference >= 0, axis=0)) for panel in panels)
    )


def _site_eligible(
    families: Sequence[ReleaseFamily], component: FounderComponent, offsets: np.ndarray
) -> np.ndarray:
    """bool[L] mask excluding strict interiors of release families with panels other than equal-F."""
    n_sites = int(offsets[-1])
    diff = np.zeros(n_sites + 1, dtype=np.int32)
    c_start = int(component.start)
    has_any = False
    for family in families:
        if family.get("panels") and family.get("reason") != _EQUAL_F:
            lo = int(family["start"]) - c_start
            hi = int(family["stop"]) - c_start
            s0 = int(offsets[lo]) + 1
            s1 = int(offsets[hi])
            if s0 < s1:
                diff[s0] += 1
                diff[s1] -= 1
                has_any = True
    if not has_any:
        return np.ones(n_sites, dtype=bool)
    return np.cumsum(diff[:-1]) == 0


def _family_rows_changed(families, component, before, after) -> bool:
    """Whether a retained family's multiset of whole prepared-row paths changed within its span."""
    active = [family for family in families if family.get("panels")]
    if not active:
        return False
    before_arr = np.asarray(before)
    after_arr = np.asarray(after)
    if before_arr.shape[0] != after_arr.shape[0]:
        return True
    c_start = int(component.start)
    if before_arr.shape != after_arr.shape:
        return any(
            orders.panel_key(before_arr[:, int(f["start"]) - c_start : int(f["stop"]) - c_start])
            != orders.panel_key(after_arr[:, int(f["start"]) - c_start : int(f["stop"]) - c_start])
            for f in active
        )
    k_rows, n_cols = before_arr.shape
    col_diff = np.empty(n_cols + 1, dtype=np.int64)
    col_diff[0] = 0
    if n_cols:
        np.cumsum(np.any(before_arr != after_arr, axis=0), out=col_diff[1:])
    if col_diff[n_cols] == 0:
        return False
    pending: list[tuple[int, int]] = []
    seen_spans: set[tuple[int, int]] = set()
    total_width = 0
    for family in active:
        lo = int(family["start"]) - c_start
        hi = int(family["stop"]) - c_start
        if not (0 <= lo <= hi <= n_cols):
            if orders.panel_key(before_arr[:, lo:hi]) != orders.panel_key(after_arr[:, lo:hi]):
                return True
            continue
        if lo == hi or col_diff[hi] == col_diff[lo]:
            continue
        span = (lo, hi)
        if span not in seen_spans:
            seen_spans.add(span)
            pending.append(span)
            total_width += hi - lo
    if not pending:
        return False
    if total_width <= 4 * max(1, n_cols):
        return any(
            orders.panel_key(before_arr[:, lo:hi]) != orders.panel_key(after_arr[:, lo:hi])
            for lo, hi in pending
        )
    # Reject immediately whenever any column inside a pending span differs as a multiset of entries.
    sorted_diff = np.empty(n_cols + 1, dtype=np.int64)
    sorted_diff[0] = 0
    np.cumsum(np.any(np.sort(before_arr, axis=0) != np.sort(after_arr, axis=0), axis=0), out=sorted_diff[1:])
    min_lo = n_cols
    max_hi = 0
    by_lo: dict[int, list[int]] = defaultdict(list)
    for lo, hi in pending:
        if sorted_diff[hi] != sorted_diff[lo]:
            return True
        by_lo[lo].append(hi)
        if lo < min_lo:
            min_lo = lo
        if hi > max_hi:
            max_hi = hi
    # Exact right-to-left LCP sweep in O(K^2 * (B + |pending|)) time and O(K^2) RAM (zero hash collisions):
    # with equal row counts K, multisets before[:, lo:hi] and after[:, lo:hi] coincide iff every row of
    # before has the same multiplicity in before[:, lo:hi] and after[:, lo:hi].
    lcp_ba = np.zeros((k_rows, k_rows), dtype=np.int32)
    lcp_bb = np.zeros((k_rows, k_rows), dtype=np.int32)
    for j in range(max_hi - 1, min_lo - 1, -1):
        b_col = before_arr[:, j]
        a_col = after_arr[:, j]
        lcp_ba += 1
        lcp_ba *= b_col[:, None] == a_col[None, :]
        lcp_bb += 1
        lcp_bb *= b_col[:, None] == b_col[None, :]
        ends = by_lo.get(j)
        if ends is not None:
            for hi in ends:
                width = hi - j
                if not np.array_equal((lcp_bb >= width).sum(axis=1), (lcp_ba >= width).sum(axis=1)):
                    return True
    return False


def _empty_report(number: int, component: FounderComponent) -> dict[str, Any]:
    return dict(
        component=int(number),
        founders=int(component.founders),
        blocks=int(component.stop - component.start),
        passes=[],
        commitments=0,
    )


def empty_exchange(components: Sequence[FounderComponent] | int = 0) -> dict[str, Any]:
    """The exchange record of a product without exchange rows."""
    record = encode_exchange([])
    reports = [] if isinstance(components, int) else [_empty_report(n, c) for n, c in enumerate(components)]
    record["report"] = dict(components=reports, commitments=0)
    return record


def _update_windows(
    base_windows: Windows,
    evidence: np.ndarray,
    kept: np.ndarray,
    old_partial: np.ndarray,
    new_partial: np.ndarray,
    hazards: np.ndarray,
    *,
    changed_spans: Sequence[tuple[int, int]] | None = None,
) -> Windows:
    """Update a component's Windows for ``new_partial``, reusing resident logs and switch costs when possible."""
    if new_partial is old_partial or (changed_spans is None and np.array_equal(new_partial, old_partial)):
        return base_windows
    samples, sites = base_windows.samples, base_windows.sites
    new_count = int(np.count_nonzero(new_partial))
    if (
        base_windows.resident
        and base_windows._logs is not None
        and resident_bytes(samples, sites, new_count) <= RESIDENT_BYTES
    ):
        updated = _windows(evidence, kept, new_partial, hazards)
        old_logs, old_plogs, old_pmap = base_windows._logs
        new_plogs = np.zeros((samples, max(1, new_count), 4), dtype=np.float64)
        new_pmap = np.full(sites, -1, np.int64)
        if new_count:
            new_pmap[updated.partial] = np.arange(new_count, dtype=np.int64)
            reused = old_partial & updated.partial
            if np.any(reused):
                new_plogs[:, new_pmap[reused], :] = old_plogs[:, old_pmap[reused], :]
            added = updated.partial & ~old_partial
            if np.any(added):
                delta_pmap = np.full(sites, -1, np.int64)
                delta_pmap[added] = new_pmap[added]
                if changed_spans is not None:
                    spans = [(int(lo), int(hi)) for lo, hi in changed_spans if lo < hi and np.any(added[lo:hi])]
                else:
                    padded = np.empty(sites + 2, dtype=np.bool_)
                    padded[0] = False
                    padded[-1] = False
                    padded[1:-1] = added
                    run_starts = np.flatnonzero(~padded[:-1] & padded[1:])
                    run_ends = np.flatnonzero(padded[:-1] & ~padded[1:])
                    spans = list(zip(run_starts.tolist(), run_ends.tolist(), strict=True))
                for r_lo, r_hi in spans:
                    _fill_partial(
                        updated.evidence,
                        updated.kept,
                        updated.partial,
                        new_plogs,
                        delta_pmap,
                        0,
                        0,
                        samples,
                        r_lo,
                        r_hi,
                    )
        updated._logs = (old_logs, new_plogs, new_pmap)
        for key, view in base_windows._costs.items():
            updated._costs[key] = (
                updated.evidence,
                updated.kept,
                updated.partial,
                updated._cost_map,
                old_logs,
                new_plogs,
                new_pmap,
                view[7],
                view[8],
                view[9],
            )
        return updated
    return _windows(evidence, kept, new_partial, hazards)


def _panel_digest(panel) -> bytes:
    """32-byte BLAKE2b digest of a panel's canonical sorted rows (exact compact equivalent of orders.panel_key)."""
    digest = hashlib.blake2b(digest_size=32)
    try:
        arr = np.asarray(panel, dtype=np.int64)
    except (TypeError, ValueError):
        arr = None
    if arr is not None and arr.ndim == 2:
        if arr.shape[0] > 1 and arr.shape[1] > 0:
            ordered = np.ascontiguousarray(arr[orders.canonical_order(arr)], dtype="<i8")
        else:
            ordered = np.ascontiguousarray(arr, dtype="<i8")
        digest.update(b"D")
        digest.update(struct.pack("<QQ", ordered.shape[0], ordered.shape[1]))
        if ordered.size:
            digest.update(memoryview(ordered).cast("B"))
        return digest.digest()
    rows = orders.panel_key(panel)
    digest.update(b"R")
    digest.update(struct.pack("<Q", len(rows)))
    for row in rows:
        row_arr = np.asarray(row, dtype="<i8")
        digest.update(struct.pack("<Q", len(row_arr)))
        if row_arr.size:
            digest.update(memoryview(row_arr).cast("B"))
    return digest.digest()


def _panel_row_order_digest(panel) -> bytes:
    """32-byte BLAKE2b digest of a panel's exact row-ordered entries (preserves row indices for v_idx)."""
    arr = np.ascontiguousarray(panel, dtype="<i8")
    digest = hashlib.blake2b(digest_size=32)
    digest.update(struct.pack("<Q", arr.ndim))
    for dim in arr.shape:
        digest.update(struct.pack("<Q", dim))
    if arr.size:
        digest.update(memoryview(arr).cast("B"))
    return digest.digest()


class _ExchangeScorer:
    """Exact per-sample scorer for both exchange passes without surrogate emissions or a window solver."""

    def __init__(
        self,
        panels,
        latent,
        offsets,
        samples,
        windows,
        normalisers,
        *,
        leaves=None,
        leaf_overrides: dict[int, np.ndarray] | None = None,
        leaves_lock: threading.Lock | None = None,
        owner: _ExchangeBuilder | None = None,
        version: int = 0,
    ):
        if leaves is None:
            self._leaves = List(
                [coded_leaf(panel, None if latent is None else latent[block]) for block, panel in enumerate(panels)]
            )
        elif isinstance(leaves, List):
            self._leaves = leaves
        else:
            self._leaves = List(leaves)
        self._leaf_overrides = dict(leaf_overrides) if leaf_overrides else None
        self._leaves_lock = leaves_lock
        self._owner = owner
        self._version = int(version)
        self._offsets = offsets
        self._samples = int(samples)
        self._windows = windows
        self._normalisers = normalisers
        self._scores: dict[bytes, np.ndarray] = {}
        self._interval_ckpts: dict[bytes, tuple[np.ndarray, int, np.ndarray, np.ndarray, np.ndarray | None]] = {}

    def _materialize_alleles(self, panel_i64: np.ndarray) -> np.ndarray:
        owner = self._owner
        if owner is None or self._leaves_lock is None:
            return selected_alleles(self._leaves, self._offsets, panel_i64)
        with self._leaves_lock:
            owner = self._owner
            if owner is None:
                return selected_alleles(self._leaves, self._offsets, panel_i64)
            if self._version != owner._version:
                snap = list(owner._base_leaves)
                for ver, undo in reversed(owner._undo):
                    if ver <= self._version:
                        break
                    for blk, old_leaf in undo.items():
                        snap[blk] = old_leaf
                if self._leaf_overrides:
                    for blk, new_leaf in self._leaf_overrides.items():
                        snap[blk] = new_leaf
                if snap:
                    self._leaves = List(snap)
                self._leaf_overrides = None
                self._owner = None
                return selected_alleles(self._leaves, self._offsets, panel_i64)
            overrides = self._leaf_overrides
            if not overrides:
                return selected_alleles(self._leaves, self._offsets, panel_i64)
            saved = [(blk, self._leaves[blk]) for blk in overrides]
            try:
                for blk, new_leaf in overrides.items():
                    self._leaves[blk] = new_leaf
                return selected_alleles(self._leaves, self._offsets, panel_i64)
            finally:
                for blk, old_leaf in saved:
                    self._leaves[blk] = old_leaf

    def per_sample(self, panel, budget):
        key = _panel_digest(panel)
        cached = self._scores.get(key)
        if cached is not None:
            return cached
        k = len(panel)
        with budget.scope(sample_threads(self._samples, budget)):
            alleles = self._materialize_alleles(np.ascontiguousarray(panel, np.int64))
        if not self._windows.resident:
            lock = self._leaves_lock
            if lock is not None:
                with lock:
                    owner = self._owner
                    same_base = owner is not None and self._windows is owner._base_windows
            else:
                owner = self._owner
                same_base = owner is not None and self._windows is owner._base_windows
            if same_base and owner is not None:
                owner._ensure_lease(k, windows=self._windows)
        with budget.scope(sample_threads(self._samples, budget)):
            window = self._windows.view(k, False)
        with budget.scope(sample_threads(self._samples, budget)):
            scores = np.asarray(
                score_panel(alleles, window, sample_ranges(self._samples, budget), PAIR_TABLE_BYTES, budget)
            )
        scores = scores + self._normalisers(k, budget)
        self._scores[key] = scores
        return scores

    def _window_view_for(self, k: int, budget):
        if not self._windows.resident:
            lock = self._leaves_lock
            if lock is not None:
                with lock:
                    owner = self._owner
                    same_base = owner is not None and self._windows is owner._base_windows
            else:
                owner = self._owner
                same_base = owner is not None and self._windows is owner._base_windows
            if same_base and owner is not None:
                owner._ensure_lease(k, windows=self._windows)
        with budget.scope(sample_threads(self._samples, budget)):
            return self._windows.view(k, False)

    def per_sample_swaps(self, panel, swaps: Sequence[tuple[int, int, int]], budget) -> np.ndarray:
        """Exact per-sample scores ``float64[samples, len(swaps)]`` for suffix swaps ``(a, b, site)`` on ``self._windows``."""
        n_swaps = len(swaps)
        if n_swaps == 0:
            return np.empty((self._samples, 0), np.float64)
        k = len(panel)
        with budget.scope(sample_threads(self._samples, budget)):
            alleles = self._materialize_alleles(np.ascontiguousarray(panel, np.int64))
        window = self._window_view_for(k, budget)
        # Group swap requests by unique ascending physical cut site, then map back to caller order.
        by_cut: dict[int, list[tuple[int, int, int]]] = {}
        for pos, (a_i, b_i, site_i) in enumerate(swaps):
            a_p, b_p = (int(a_i), int(b_i)) if a_i < b_i else (int(b_i), int(a_i))
            by_cut.setdefault(int(site_i), []).append((a_p, b_p, pos))
        cuts_list = sorted(by_cut)
        offsets_list = [0]
        trials_list: list[int] = []
        dest_order: list[int] = []
        for cut in cuts_list:
            for a_p, b_p, pos in by_cut[cut]:
                pair_id = a_p * (2 * k - a_p - 1) // 2 + (b_p - a_p - 1)
                trials_list.append(pair_id)
                dest_order.append(pos)
            offsets_list.append(len(trials_list))
        cuts_arr = np.asarray(cuts_list, np.int64)
        offsets_arr = np.asarray(offsets_list, np.int64)
        trials_arr = np.asarray(trials_list, np.int64)
        with budget.scope(sample_threads(self._samples, budget)):
            raw = window_score_suffix_swaps(alleles, window, self._samples, cuts_arr, offsets_arr, trials_arr)
        norm = np.asarray(self._normalisers(k, budget), np.float64)
        if norm.ndim == 0:
            raw = raw + float(norm)
        else:
            raw = raw + norm[:, None]
        out = np.empty_like(raw)
        out[:, np.asarray(dest_order, np.intp)] = raw
        return out

    def verify_interval(self, base_panel, v_idx: int, left: int, right: int, edit_codes: np.ndarray, budget) -> np.ndarray:
        """Exact per-sample score for replacing founder ``v_idx`` on ``[left, right)`` using cached window checkpoints."""
        k = len(base_panel)
        key = _panel_row_order_digest(base_panel)
        window = self._window_view_for(k, budget)
        cached = self._interval_ckpts.get(key)
        if cached is None:
            self._interval_ckpts.clear()
            with budget.scope(sample_threads(self._samples, budget)):
                alleles = self._materialize_alleles(np.ascontiguousarray(base_panel, np.int64))
                ck_step, fwd_ck, bwd_ck, base_dos = window_build_checkpoints(alleles, window, self._samples)
            cached = (alleles, ck_step, fwd_ck, bwd_ck, base_dos)
            self._interval_ckpts[key] = cached
        alleles, ck_step, fwd_ck, bwd_ck, base_dos = cached
        with budget.scope(sample_threads(self._samples, budget)):
            scores = window_score_interval_edit(
                alleles, int(v_idx), int(left), int(right),
                np.ascontiguousarray(edit_codes, np.int16),
                window, self._samples, ck_step, fwd_ck, bwd_ck, base_dos,
            )
        return scores + self._normalisers(k, budget)


class _ExchangeBuilder:
    """Incremental scorer builder that updates cached block leaves, base_partial and base_windows in O(|changed|)."""

    def __init__(self, panels, latent, evidence, kept, offsets, hazards, normalisers, team):
        self._evidence = evidence
        self._kept = kept
        self._offsets = offsets
        self._hazards = hazards
        self._samples = int(evidence.shape[0])
        self._normalisers = normalisers
        self._team = team
        self._base_panels = list(panels)
        self._base_latent = list(latent)
        self._base_block_partial = [
            self._block_partial(block, panel) for block, panel in enumerate(self._base_panels)
        ]
        self._base_leaves = [
            coded_leaf(panel, self._base_latent[block]) for block, panel in enumerate(self._base_panels)
        ]
        self._base_typed_leaves: List | None = List(self._base_leaves) if self._base_leaves else None
        self._base_partial = (
            np.concatenate(self._base_block_partial) if self._base_block_partial else np.empty(0, np.bool_)
        )
        self._base_windows = _windows(evidence, kept, self._base_partial, hazards)
        self._leaves_lock = threading.Lock()
        self._version = 0
        self._undo: list[tuple[int, dict[int, np.ndarray]]] = []
        self._active_scorers: WeakSet[_ExchangeScorer] = WeakSet()
        self._leases: dict[tuple[int, int, int], Any] = {}

    def _ensure_lease(self, founders: int, *, windows: Windows | None = None) -> None:
        tid = threading.get_ident()
        k = int(founders)
        with self._leaves_lock:
            target = self._base_windows if windows is None else windows
            if target.resident or target is not self._base_windows:
                return
            win_id = id(target)
            lease_key = (tid, win_id, k)
            stale = [self._leases.pop(ek) for ek in [key for key in self._leases if key[0] == tid and key[1] != win_id]]
            already = lease_key in self._leases
        for old_lease in stale:
            old_lease.__exit__(None, None, None)
        if already:
            return
        lease = target.lease(k)
        lease.__enter__()
        with self._leaves_lock:
            if lease_key in self._leases or target is not self._base_windows:
                discard = lease
            else:
                self._leases[lease_key] = lease
                discard = None
        if discard is not None:
            discard.__exit__(None, None, None)

    def close(self) -> None:
        """Release any open streaming window leases held by the calling thread."""
        tid = threading.get_ident()
        with self._leaves_lock:
            to_close = [self._leases.pop(k) for k in [key for key in self._leases if key[0] == tid]]
        for lease in to_close:
            lease.__exit__(None, None, None)

    def _block_partial(self, block: int, panel: PreparedPanel) -> np.ndarray:
        lo, hi = int(self._offsets[block]), int(self._offsets[block + 1])
        return self._kept[lo:hi] & np.any(panel.inference < 0, axis=0)

    def _diff(self, trial_panels, trial_latent, *, changed_blocks: Sequence[int] | None = None):
        if changed_blocks is not None:
            changed = [
                block
                for block in dict.fromkeys(changed_blocks)
                if trial_panels[block] is not self._base_panels[block]
                or trial_latent[block] is not self._base_latent[block]
            ]
        else:
            changed = [
                block
                for block, (panel, lat) in enumerate(zip(trial_panels, trial_latent, strict=True))
                if panel is not self._base_panels[block] or lat is not self._base_latent[block]
            ]
        if not changed:
            return changed, {}, self._base_partial, {}
        leaf_updates: dict[int, np.ndarray] = {}
        partial_updates: dict[int, np.ndarray] = {}
        trial_partial = None
        for block in changed:
            panel = trial_panels[block]
            leaf_updates[block] = coded_leaf(panel, trial_latent[block])
            block_part = self._block_partial(block, panel)
            if not np.array_equal(block_part, self._base_block_partial[block]):
                if trial_partial is None:
                    trial_partial = self._base_partial.copy()
                lo, hi = int(self._offsets[block]), int(self._offsets[block + 1])
                trial_partial[lo:hi] = block_part
                partial_updates[block] = block_part
        return changed, leaf_updates, (self._base_partial if trial_partial is None else trial_partial), partial_updates

    def _build_windows(
        self,
        base_windows: Windows,
        base_partial: np.ndarray,
        partial: np.ndarray,
        *,
        changed_spans: Sequence[tuple[int, int]] | None = None,
    ) -> Windows:
        if partial is base_partial or (changed_spans is None and np.array_equal(partial, base_partial)):
            return base_windows
        with self._team.scope(sample_threads(self._samples, self._team)):
            return _update_windows(
                base_windows,
                self._evidence,
                self._kept,
                base_partial,
                partial,
                self._hazards,
                changed_spans=changed_spans,
            )

    def windows_for(
        self, partial: np.ndarray, *, changed_spans: Sequence[tuple[int, int]] | None = None
    ) -> Windows:
        with self._leaves_lock:
            base_windows = self._base_windows
            base_partial = self._base_partial
        return self._build_windows(base_windows, base_partial, partial, changed_spans=changed_spans)

    def _apply_commit_locked(self, panels, latent, changed: list[int], leaf_updates: dict[int, np.ndarray]) -> None:
        old_leaves = {block: self._base_leaves[block] for block in changed}
        typed = self._base_typed_leaves
        for block in changed:
            self._base_panels[block] = panels[block]
            self._base_latent[block] = latent[block]
            leaf = leaf_updates[block]
            self._base_leaves[block] = leaf
            if typed is not None:
                typed[block] = leaf
        self._version += 1
        live_versions = [s._version for s in self._active_scorers if s._owner is self]
        if live_versions:
            min_v = min(live_versions)
            if min_v < self._version:
                self._undo.append((self._version, old_leaves))
            if self._undo:
                self._undo = [(ver, undo) for ver, undo in self._undo if ver > min_v]
        elif self._undo:
            self._undo.clear()

    def _make_scorer_locked(
        self, trial_panels, trial_latent, windows: Windows, leaf_updates: dict[int, np.ndarray]
    ) -> _ExchangeScorer:
        if self._base_typed_leaves is not None:
            scorer = _ExchangeScorer(
                trial_panels,
                trial_latent,
                self._offsets,
                self._samples,
                windows,
                self._normalisers,
                leaves=self._base_typed_leaves,
                leaf_overrides=leaf_updates or None,
                leaves_lock=self._leaves_lock,
                owner=self,
                version=self._version,
            )
            self._active_scorers.add(scorer)
            return scorer
        return _ExchangeScorer(
            trial_panels, trial_latent, self._offsets, self._samples, windows, self._normalisers, leaves=[]
        )

    def commit(self, panels, latent, *, changed_blocks: Sequence[int] | None = None) -> None:
        while True:
            with self._leaves_lock:
                ver = self._version
                changed, leaf_updates, new_partial, partial_updates = self._diff(
                    panels, latent, changed_blocks=changed_blocks
                )
                if not changed:
                    return
                if not partial_updates:
                    self._apply_commit_locked(panels, latent, changed, leaf_updates)
                    return
                base_windows = self._base_windows
                base_partial = self._base_partial
            spans = [(int(self._offsets[b]), int(self._offsets[b + 1])) for b in partial_updates]
            next_windows = self._build_windows(base_windows, base_partial, new_partial, changed_spans=spans)
            with self._leaves_lock:
                if self._version != ver:
                    continue
                self._base_windows = next_windows
                self._base_partial = new_partial
                for block, block_part in partial_updates.items():
                    self._base_block_partial[block] = block_part
                self._apply_commit_locked(panels, latent, changed, leaf_updates)
            self.close()
            return

    def __call__(self, trial_panels, trial_latent, *, changed_blocks: Sequence[int] | None = None) -> _ExchangeScorer:
        while True:
            with self._leaves_lock:
                ver = self._version
                _changed, leaf_updates, trial_partial, partial_updates = self._diff(
                    trial_panels, trial_latent, changed_blocks=changed_blocks
                )
                if not partial_updates:
                    return self._make_scorer_locked(trial_panels, trial_latent, self._base_windows, leaf_updates)
                base_windows = self._base_windows
                base_partial = self._base_partial
            spans = [(int(self._offsets[b]), int(self._offsets[b + 1])) for b in partial_updates]
            windows = self._build_windows(base_windows, base_partial, trial_partial, changed_spans=spans)
            with self._leaves_lock:
                if self._version != ver:
                    continue
                return self._make_scorer_locked(trial_panels, trial_latent, windows, leaf_updates)


def exchange_component(
    number: int,
    component: FounderComponent,
    panels: Sequence[PreparedPanel],
    evidence: np.ndarray,
    context: MacroContext | None,
    settings: RefinementSettings,
    families: Sequence[ReleaseFamily],
    team: Any,
    *,
    max_passes: int | None = None,
    scratch: str | None = None,
) -> tuple[FounderComponent, list[tuple], tuple[ReleaseFamily, ...], dict[str, Any]]:
    """One component's exchange step: (component, exchange rows, the component's release families, report).

    panels: the completion's prepared panels of the component; evidence: float32 (S, L_c, 3) its centred scoring
    view (component_evidence); context, settings: those of its level's refinement; families: the release families
    lying in the component; team: the task's thread team. Exchange rows: [(component-local block, source row,
    start, stop, donor, alleles, released)] in commitment order (alleles = the row's reading, released = its
    released calls; both None for a splice row). Publish only converged, retained-safe fits, trying
    shorter prefixes when a pass with several commitments cannot be polished.
    """
    rows = np.ascontiguousarray(component.rows, np.int64)
    founders, blocks = rows.shape
    report = _empty_report(number, component)
    families = tuple(families)
    if not has_candidates(component, panels):
        return component, [], families, report
    retained = tuple(family for family in families if family.get("reason") != _EQUAL_F)
    panels = list(panels)
    latent: list[np.ndarray | None] = [None] * blocks
    floor = float(ACCEPTANCE_GAIN_FLOOR)
    config = settings.config
    if settings.genetic_map is None:
        raise ValueError("founder refinement needs the contig's genetic map (map-derived switch costs)")
    if config.genotype_error != DEFAULT_GENOTYPE_ERROR:
        raise ValueError("the robust emission's genotype error is fixed at 0.01")
    evidence = frozen(evidence, np.float32)
    samples = int(evidence.shape[0])
    offsets = np.asarray([0, *np.cumsum([panel.sites for panel in panels])], np.int64)
    kept = np.concatenate(
        [np.asarray(panel.kept, np.bool_) & np.any(panel.inference >= 0, axis=0) for panel in panels]
    )
    positions = np.concatenate([np.asarray(panel.positions, np.int64) for panel in panels])
    hazards = map_hazards(positions, settings.genetic_map, config.reset_rate, config.map_probability_floor)
    normalisers_cache: dict[int, np.ndarray] = {}

    def normalisers(k: int, budget: Any) -> np.ndarray:
        found = normalisers_cache.get(k)
        if found is None:
            with budget.scope(sample_threads(samples, budget)):
                found = map_normalisers(evidence, kept, hazards, float(k))
            normalisers_cache[k] = found
        return found

    build = _ExchangeBuilder(panels, latent, evidence, kept, offsets, hazards, normalisers, team)
    try:
        return _run_exchange_component(
            number, component, rows, founders, panels, latent, evidence, kept, offsets, hazards,
            context, settings, families, retained, build, team, report, floor, max_passes, scratch,
        )
    finally:
        build.close()


def _retained_safe_prefix(
    pass_fn,
    pass_args: tuple,
    pass_kwargs: dict[str, Any],
    start_rows: np.ndarray,
    ref_rows: np.ndarray,
    start_panels: list[PreparedPanel],
    start_latent: list[np.ndarray | None],
    retained: tuple[ReleaseFamily, ...],
    component: FounderComponent,
    build: _ExchangeBuilder,
    initial_outcome: dict[str, Any],
) -> tuple[np.ndarray, list[PreparedPanel], list[np.ndarray | None], list[tuple], dict[str, Any]]:
    """Replay a multi-move exchange pass 1 round at a time to retain the longest retained-safe prefix (D05-04)."""
    cur_rows = start_rows.copy()
    cur_panels = list(start_panels)
    cur_latent = list(start_latent)
    build.commit(cur_panels, cur_latent)
    accepted_count = len(initial_outcome.get("accepted", ()))
    safe_added: list[tuple] = []
    safe_rounds: list[dict[str, Any]] = []
    safe_accepted: list[dict[str, Any]] = []
    safe_f: float | None = None
    if accepted_count > 1:
        for _ in range(accepted_count):
            next_rows, next_panels, next_latent, step_added, step_out = pass_fn(
                cur_rows, cur_panels, cur_latent, *pass_args, max_rounds=1, **pass_kwargs
            )
            if not step_out.get("accepted"):
                break
            if _family_rows_changed(retained, component, ref_rows, next_rows):
                build.commit(cur_panels, cur_latent)
                break
            cur_rows, cur_panels, cur_latent = next_rows, next_panels, next_latent
            safe_added.extend(step_added)
            safe_rounds.extend(step_out.get("rounds", ()))
            safe_accepted.extend(step_out.get("accepted", ()))
            safe_f = step_out.get("F_committed")
    clipped = dict(initial_outcome)
    clipped["rounds"] = safe_rounds
    clipped["accepted"] = safe_accepted
    clipped["F_committed"] = safe_f
    clipped["retained_prefix_clipped"] = True
    return cur_rows, cur_panels, cur_latent, safe_added, clipped


def _format_exchange_moves(outcome: Mapping[str, Any], site_outcome: Mapping[str, Any]) -> str:
    """Format accepted diplotype and site exchange moves for diagnostic logging."""
    described = [
        (f"diplotype row {move['v']} via {move['w']} on [{move['start']}, {move['stop']})", move)
        for move in outcome["accepted"]
    ] + [
        (f"site rows {move['rows']} at {move['site']}", move) for move in site_outcome["accepted"]
    ]
    return ", ".join(
        f"{description} {move['gain']:.6g} nats ({move['gain_without_top']:.6g} without strongest)"
        for description, move in described
    )


def _run_exchange_component(
    number: int,
    component: FounderComponent,
    rows: np.ndarray,
    founders: int,
    panels: list[PreparedPanel],
    latent: list[np.ndarray | None],
    evidence: np.ndarray,
    kept: np.ndarray,
    offsets: np.ndarray,
    hazards: np.ndarray,
    context: MacroContext | None,
    settings: RefinementSettings,
    families: tuple[ReleaseFamily, ...],
    retained: tuple[ReleaseFamily, ...],
    build: _ExchangeBuilder,
    team: Any,
    report: dict[str, Any],
    floor: float,
    max_passes: int | None,
    scratch: str | None,
) -> tuple[FounderComponent, list[tuple], tuple[ReleaseFamily, ...], dict[str, Any]]:
    active_families = families
    entries: list[tuple] = []
    config = settings.config

    base_eligible = _site_eligible(retained, component, offsets)
    eligible = base_eligible
    pass_cap = int(EXCHANGE_COMPONENT_MAX_PASSES) if max_passes is None else max(0, int(max_passes))
    accepted_passes = 0
    retry_limit: int | None = None
    with team.scope():
        while accepted_passes < pass_cap:
            start = rows.copy()
            panels_start = list(panels)
            latent_start = list(latent)
            snapshot = (panels_start, latent_start, len(entries), active_families, report["commitments"])
            rows, panels, latent, added_dip, outcome = exchange_pass(
                rows, panels, latent, evidence, kept, hazards, build, team,
                max_rounds=retry_limit,
            )
            if retained and outcome["accepted"] and _family_rows_changed(retained, component, start, rows):
                rows, panels, latent, added_dip, outcome = _retained_safe_prefix(
                    exchange_pass,
                    (evidence, kept, hazards, build, team),
                    {},
                    start,
                    start,
                    panels_start,
                    latent_start,
                    retained,
                    component,
                    build,
                    outcome,
                )
            entries.extend(added_dip)
            rows_pre_site = rows.copy()
            panels_pre_site = list(panels)
            latent_pre_site = list(latent)
            site_kwargs = dict(reset_rate=config.reset_rate, scratch=scratch_arrays(scratch))
            rows, panels, latent, added_site, site_outcome = site_exchange_pass(
                rows, panels, latent, evidence, kept, hazards, eligible,
                build, team, **site_kwargs,
                max_rounds=None if retry_limit is None else max(0, retry_limit - len(outcome["accepted"])),
            )
            if retained and site_outcome["accepted"] and _family_rows_changed(retained, component, start, rows):
                rows, panels, latent, added_site, site_outcome = _retained_safe_prefix(
                    site_exchange_pass,
                    (evidence, kept, hazards, eligible, build, team),
                    site_kwargs,
                    rows_pre_site,
                    start,
                    panels_pre_site,
                    latent_pre_site,
                    retained,
                    component,
                    build,
                    site_outcome,
                )
            for round_ in site_outcome["rounds"]:
                for trial in round_["pricing_disagreements"]:
                    record_diagnostic(
                        f"[site exchange component {number} site {trial['site']} rows {trial['rows']}] "
                        f"priced gain {trial['priced_gain']:.6g} nats "
                        f"({trial['priced_gain_without_top']:.6g} without strongest), "
                        f"exact gain {trial['gain']:.6g} nats ({trial['gain_without_top']:.6g} without strongest)"
                    )
            entries.extend(added_site)
            passed = dict(
                outcome, site_exchange=site_outcome, rows_start=start.tolist(), rows_committed=rows.tolist(),
                polish=None,
            )
            if retry_limit is not None:
                passed["retry_max_moves"] = retry_limit
            report["passes"].append(passed)
            commitments = len(outcome["accepted"]) + len(site_outcome["accepted"])
            if not commitments:
                break
            report["commitments"] += commitments
            expected = outcome["F_committed"]
            if site_outcome["accepted"]:
                if expected is not None and site_outcome["accepted"][0]["F_before"] < expected - floor:
                    raise InvariantError("an exchange commitment lowered the exact objective")
                expected = site_outcome["F_committed"]
            # A proposed exchange edits binary alleles. Its price and the
            # commitment check both use those alleles. Final polish must
            # compare the original and edited paths under the graded model
            # on the same augmented alphabet, including source identities.
            graded = any(
                p.reading_level is not None and np.any(scoring_alleles(p) > 1) for p in panels
            )
            if graded:
                structural = panel_objective(np.asarray(build(panels, latent).per_sample(rows, team), np.float64))
                if structural < float(expected) - floor:
                    raise InvariantError("an exchange commitment lowered the structural objective")

            def polish_windows(ev, kp, part, haz):
                if not graded:
                    return build.windows_for(part)
                # The structural scorer already owns its resident tables.
                return Windows(ev, kp, part, haz, resident=False, capacity=window_sites(len(ev)))

            engine = SweepEngine(
                _workspace(
                    panels,
                    latent,
                    evidence,
                    settings,
                    windows_factory=polish_windows,
                ),
                context,
                settings.config,
                None,
                f"component{number}.exchange",
                counter=orders.SharedCounter(),
                census_prefix=f"L{settings.level}/{int(component.start)}-{int(component.stop)}/K{int(founders)}/exchange",
                census=settings.census,
                source_start=component.start,
                reverse=settings.reverse,
            )
            before = float(panel_objective(np.asarray(engine.per_sample(rows, team), np.float64)))
            if not graded and before < float(expected) - floor:
                raise InvariantError("an exchange commitment lowered the exact objective")
            original = float(panel_objective(np.asarray(engine.per_sample(start, team), np.float64))) if graded else None
            label = f"exchange.polish{len(report['passes'])}"
            polish_issue: str | None = None
            polished: np.ndarray | None = None
            after = before
            live: Sequence[Any] = ()
            try:
                with engine.component_store(*component_store_bytes(len(engine.windows.templates), founders)):
                    fit = engine.converge(rows, label, team, polish=bool(getattr(settings.config, "polish", False)))
                    chosen, scores, live = fit, engine.per_sample(fit.rows, team), ()
                    if fit.summary.converged:
                        chosen, scores, live = _terminal_family(engine, [fit], fit, scores, team)
            except WindowWorkLimit:
                passed["polish"] = dict(
                    label=label, F_before=before, F_after=before, changed=False, converged=False,
                    window_work_limit=True,
                )
                polish_issue = "window work limit"
            else:
                polished = np.ascontiguousarray(chosen.rows, np.int64)
                after = float(panel_objective(np.asarray(scores, np.float64)))
                if after < before - floor:
                    raise InvariantError("the fit after an exchange lowered the exact objective")
                changed = orders.panel_key(polished) != orders.panel_key(rows)
                passed["polish"] = dict(
                    label=label, F_before=before, F_after=after, changed=changed,
                    converged=bool(fit.summary.converged),
                )
                if not fit.summary.converged:
                    polish_issue = "fit did not converge"
                elif original is not None and after < original - floor:
                    polish_issue = "lower graded assembly score"
                elif _family_rows_changed(retained, component, start, polished):
                    polish_issue = "release family rows changed"
            if polish_issue is not None:
                moves = _format_exchange_moves(outcome, site_outcome)
                # A structural improvement alone cannot replace a verified fit.
                # Restore all panel, release and builder state before trying a
                # shorter prefix. Each retry at most halves the number of moves.
                rows = start
                panels, latent, entry_count, active_families, report["commitments"] = snapshot
                build.commit(panels, latent)
                del entries[entry_count:]
                passed["reverted"] = polish_issue
                record_diagnostic(f"[exchange component {number}] reverted ({polish_issue}): {moves}")
                if commitments <= 1:
                    break
                retry_limit = commitments // 2
                continue
            accepted_passes += 1
            retry_limit = None
            assert polished is not None
            rows = polished
            fresh = tuple(
                ReleaseFamily.from_mapping(
                    dict(
                        family, start=int(component.start), stop=int(component.stop), source_level=int(settings.level)
                    )
                )
                for family in live
            )
            active_families = (*retained, *fresh)
            eligible = (
                _site_eligible(active_families, component, offsets)
                if any(f.get("panels") and f.get("reason") != _EQUAL_F for f in fresh)
                else base_eligible
            )
        else:
            if pass_cap > 0:
                report["pass_cap_reached"] = True
                record_diagnostic(f"[exchange component {number}] stopped at outer pass cap ({pass_cap})")
    if not report["commitments"]:
        return component, [], families, report
    rows, _ = orders.canonical_rows(rows)
    report["rows_final"] = rows.tolist()
    report["families"] = dict(replaced=len(families) - len(retained), equal_F=len(active_families) - len(retained))
    changed_component = replace(component, rows=np.ascontiguousarray(rows, np.int32))
    return changed_component, entries, active_families, report


_INF_STOP = sys.maxsize


class _FamilyNode:
    """Doubly-linked list node for exact O(1) removal and amortized O(log F) tag-ordered splicing."""

    __slots__ = ("uid", "start", "stop", "family", "tag", "prev", "nxt", "alive")

    def __init__(self, uid: int, start: int, stop: int, family: Any, tag: int = 0) -> None:
        self.uid = uid
        self.start = start
        self.stop = stop
        self.family = family
        self.tag = tag
        self.prev: _FamilyNode = self
        self.nxt: _FamilyNode = self
        self.alive = True


class _OverlappingFamilyIndex:
    """Exact containment query and in-place replacement index for overlapping/empty-span components."""

    def __init__(self, families: Sequence[ReleaseFamily], max_block: int) -> None:
        self._max_block = max(0, int(max_block))
        size = 1
        while size <= self._max_block:
            size <<= 1
        self._size = size
        self._min_stop = [_INF_STOP] * (2 * size)
        self._heaps: list[list[tuple[int, int]]] = [[] for _ in range(size)]
        self._by_uid: dict[int, _FamilyNode] = {}
        self._overflow: list[_FamilyNode] = []
        self._next_uid = 0
        self._bits = max(60, 2 * (max(1, len(families)).bit_length() + 4))
        self._head = _FamilyNode(-1, 0, 0, None, 0)
        self._tail = _FamilyNode(-2, 0, 0, None, 1 << self._bits)
        self._head.alive = False
        self._tail.alive = False
        self._head.nxt = self._tail
        self._tail.prev = self._head
        count = len(families)
        step = (1 << self._bits) // (count + 1) if count else 1
        prev = self._head
        for i, fam in enumerate(families):
            node = self._make_node(fam, (i + 1) * step)
            node.prev = prev
            node.nxt = self._tail
            prev.nxt = node
            self._tail.prev = node
            prev = node
            self._index_node(node)

    def _make_node(self, family: ReleaseFamily, tag: int = 0) -> _FamilyNode:
        uid = self._next_uid
        self._next_uid += 1
        return _FamilyNode(uid, int(family["start"]), int(family["stop"]), family, tag)

    def _index_node(self, node: _FamilyNode) -> None:
        if 0 <= node.start <= self._max_block and node.start <= node.stop and node.stop < _INF_STOP:
            self._by_uid[node.uid] = node
            heap = self._heaps[node.start]
            heapq.heappush(heap, (node.stop, node.uid))
            idx = self._size + node.start
            if node.stop < self._min_stop[idx]:
                self._min_stop[idx] = node.stop
                idx >>= 1
                while idx and node.stop < self._min_stop[idx]:
                    self._min_stop[idx] = node.stop
                    idx >>= 1
        else:
            self._overflow.append(node)

    def _refresh_leaf(self, pos: int) -> None:
        heap = self._heaps[pos]
        while heap and not self._by_uid[heap[0][1]].alive:
            _, uid = heapq.heappop(heap)
            self._by_uid.pop(uid, None)
        new_min = heap[0][0] if heap else _INF_STOP
        idx = self._size + pos
        if self._min_stop[idx] == new_min:
            return
        self._min_stop[idx] = new_min
        idx >>= 1
        while idx:
            left = self._min_stop[idx << 1]
            right = self._min_stop[idx << 1 | 1]
            val = left if left <= right else right
            if self._min_stop[idx] == val:
                break
            self._min_stop[idx] = val
            idx >>= 1

    def _relabel_all(self) -> None:
        items: list[_FamilyNode] = []
        cur = self._head.nxt
        while cur is not self._tail:
            items.append(cur)
            cur = cur.nxt
        self._bits = max(self._bits * 2, 2 * (max(1, len(items)).bit_length() + 4))
        self._tail.tag = 1 << self._bits
        step = (1 << self._bits) // (len(items) + 1)
        for i, item in enumerate(items):
            item.tag = (i + 1) * step

    def _insert_after(self, anchor: _FamilyNode, node: _FamilyNode) -> None:
        nxt = anchor.nxt
        node.prev = anchor
        node.nxt = nxt
        anchor.nxt = node
        nxt.prev = node
        if nxt.tag - anchor.tag > 1:
            node.tag = (anchor.tag + nxt.tag) >> 1
            return
        base_tag = anchor.tag
        node.tag = base_tag
        lo_node = anchor if anchor is self._head else anchor.prev
        hi_node = nxt
        left_rev: list[_FamilyNode] = [] if anchor is self._head else [anchor]
        right_list: list[_FamilyNode] = [node]
        k = 1
        pow3 = 3
        while k <= self._bits:
            width = 1 << k
            w_lo = base_tag & ~(width - 1)
            w_hi = w_lo + width
            while lo_node is not self._head and lo_node.tag >= w_lo:
                left_rev.append(lo_node)
                lo_node = lo_node.prev
            while hi_node is not self._tail and hi_node.tag < w_hi:
                right_list.append(hi_node)
                hi_node = hi_node.nxt
            count = len(left_rev) + len(right_list)
            if (count << k) <= pow3:
                items = left_rev[::-1] + right_list
                step = width // (count + 1)
                tag = w_lo + step
                for item in items:
                    item.tag = tag
                    tag += step
                return
            k += 1
            pow3 *= 3
        self._relabel_all()

    def query(self, c_start: int, c_stop: int) -> list[_FamilyNode]:
        found: list[_FamilyNode] = []
        q_lo = max(0, c_start)
        q_hi = min(self._max_block, c_stop)
        if q_lo <= q_hi and self._min_stop[1] <= c_stop:
            stack = [(1, 0, self._size - 1)]
            while stack:
                idx, lo, hi = stack.pop()
                if hi < q_lo or lo > q_hi or self._min_stop[idx] > c_stop:
                    continue
                if lo == hi:
                    heap = self._heaps[lo]
                    kept: list[tuple[int, int]] = []
                    while heap and heap[0][0] <= c_stop:
                        stop_v, uid = heapq.heappop(heap)
                        node = self._by_uid[uid]
                        if node.alive:
                            found.append(node)
                            kept.append((stop_v, uid))
                        else:
                            self._by_uid.pop(uid, None)
                    for entry in kept:
                        heapq.heappush(heap, entry)
                    self._refresh_leaf(lo)
                else:
                    mid = (lo + hi) >> 1
                    stack.append((idx << 1 | 1, mid + 1, hi))
                    stack.append((idx << 1, lo, mid))
        if self._overflow:
            live_overflow: list[_FamilyNode] = []
            for node in self._overflow:
                if node.alive:
                    live_overflow.append(node)
                    if node.start >= c_start and node.stop <= c_stop:
                        found.append(node)
            self._overflow = live_overflow
        found.sort(key=lambda node: node.tag)
        return found

    def replace(self, own_nodes: Sequence[_FamilyNode], own_after: Sequence[ReleaseFamily]) -> None:
        anchor = own_nodes[0].prev if own_nodes else self._tail.prev
        for node in own_nodes:
            node.alive = False
            node.prev.nxt = node.nxt
            node.nxt.prev = node.prev
            if 0 <= node.start <= self._max_block and node.start <= node.stop:
                heap = self._heaps[node.start]
                if heap and heap[0][1] == node.uid:
                    self._refresh_leaf(node.start)
        for fam in own_after:
            node = self._make_node(fam)
            self._insert_after(anchor, node)
            self._index_node(node)
            anchor = node

    def to_list(self) -> list[ReleaseFamily]:
        out: list[ReleaseFamily] = []
        cur = self._head.nxt
        while cur is not self._tail:
            out.append(cur.family)
            cur = cur.nxt
        return out


def exchange_components(
    components: Sequence[FounderComponent],
    prepared: Sequence[PreparedPanel],
    scoring: np.ndarray,
    contexts: Sequence[MacroContext | None],
    settings: RefinementSettings,
    families: Sequence[ReleaseFamily],
    team: Any,
    *,
    scratch: str | None = None,
) -> tuple[tuple[FounderComponent, ...], dict[str, Any], tuple[ReleaseFamily, ...]]:
    """The final components after the exchange step, the product's exchange record and its release families.

    components: the refined components of the last level; prepared: the completion's prepared panels (never
    changed; the record rebuilds the product's panels from them, apply_exchange); scoring: float32 (S, L, 3) the
    contig's centred scoring view; contexts: each component's L1 context; settings: the level's refinement
    settings; families: the level's release families; team: the task's thread team; scratch: the run's scratch base
    for oversized arrays (None: the temporary directory).
    """
    if not components:
        return (), empty_exchange(0), tuple(families)
    result, reports, rows = [], [], []
    non_empty = all(int(c.start) < int(c.stop) for c in components)
    is_sorted_disjoint = non_empty and all(
        int(components[i].stop) <= int(components[i + 1].start) for i in range(len(components) - 1)
    )
    order: list[int] | None = None
    if is_sorted_disjoint:
        order = list(range(len(components)))
    elif non_empty:
        cand = sorted(range(len(components)), key=lambda i: (int(components[i].start), int(components[i].stop), i))
        if all(int(components[cand[i]].stop) <= int(components[cand[i + 1]].start) for i in range(len(cand) - 1)):
            order = cand
    if order is not None:
        comp_starts = [int(components[i].start) for i in order]
        comp_own_idx: list[list[int]] = [[] for _ in components]
        slots: list[list[ReleaseFamily]] = [[f] for f in families]
        for fi, family in enumerate(families):
            f_start = int(family["start"])
            pos = bisect_right(comp_starts, f_start) - 1
            if pos >= 0:
                owner = order[pos]
                if int(family["stop"]) <= int(components[owner].stop):
                    comp_own_idx[owner].append(fi)
        tail: list[ReleaseFamily] = []
        for number, component in enumerate(components):
            panels = tuple(prepared[component.start : component.stop])
            if not has_candidates(component, panels):
                result.append(component)
                reports.append(_empty_report(number, component))
                continue
            held = comp_own_idx[number]
            own = [slots[fi][0] for fi in held]
            team.sample_work = int(sum(panel.sites for panel in panels)) * int(component.founders) ** 2
            changed, added, own_after, report = exchange_component(
                number, component, panels, component_evidence(scoring, panels), contexts[number], settings, own, team,
                scratch=scratch,
            )
            if report["commitments"]:
                if held:
                    slots[held[0]] = list(own_after)
                    for fi in held[1:]:
                        slots[fi] = []
                else:
                    tail.extend(own_after)
            result.append(changed)
            reports.append(report)
            rows.extend(
                (component.start + block, source, start, stop, donor, alleles, released)
                for block, source, start, stop, donor, alleles, released in added
            )
        remaining = [f for chunk in slots for f in chunk]
        remaining.extend(tail)
    else:
        index = _OverlappingFamilyIndex(families, len(prepared))
        for number, component in enumerate(components):
            panels = tuple(prepared[component.start : component.stop])
            if not has_candidates(component, panels):
                result.append(component)
                reports.append(_empty_report(number, component))
                continue
            own_nodes = index.query(int(component.start), int(component.stop))
            own = [node.family for node in own_nodes]
            team.sample_work = int(sum(panel.sites for panel in panels)) * int(component.founders) ** 2
            changed, added, own_after, report = exchange_component(
                number, component, panels, component_evidence(scoring, panels), contexts[number], settings, own, team,
                scratch=scratch,
            )
            if report["commitments"]:
                index.replace(own_nodes, own_after)
            result.append(changed)
            reports.append(report)
            rows.extend(
                (component.start + block, source, start, stop, donor, alleles, released)
                for block, source, start, stop, donor, alleles, released in added
            )
        remaining = index.to_list()
    record = encode_exchange(rows)
    record["report"] = dict(components=reports, commitments=sum(r["commitments"] for r in reports))
    return tuple(result), record, tuple(remaining)


def encode_exchange(
    rows: Sequence[tuple[int, int, int, int, int, np.ndarray | None, np.ndarray | None]]
) -> dict[str, Any]:
    """Prepared panel, source, block-local site range and donor per row, in commitment order.
    Only diplotype rows (donor -1) contribute cells to the two flat allele arrays: ``alleles`` (the row as assembly
    reads it) and ``released`` (the row's released calls; science.assembly.exchange.with_exchange_row)."""
    alleles = [np.asarray(r[5], np.int8) for r in rows if r[4] == -1]
    released = [np.asarray(r[6], np.int8) for r in rows if r[4] == -1]
    if any(a.shape != b.shape for a, b in zip(alleles, released, strict=True)):
        raise ValueError("an exchange row's read and released alleles cover the same sites")
    return dict(
        schema=SCHEMA,
        block=np.asarray([r[0] for r in rows], np.int64),
        source=np.asarray([r[1] for r in rows], np.int64),
        start=np.asarray([r[2] for r in rows], np.int64),
        stop=np.asarray([r[3] for r in rows], np.int64),
        donor=np.asarray([r[4] for r in rows], np.int64),
        alleles=np.concatenate(alleles) if alleles else np.empty(0, np.int8),
        released=np.concatenate(released) if released else np.empty(0, np.int8),
    )


def exchange_rows(
    record: Mapping[str, Any] | None
) -> list[tuple[int, int, int, int, int, np.ndarray | None, np.ndarray | None]]:
    """[(prepared panel, source, start, stop, donor, alleles, released alleles)] in append order. Splices have no
    allele payload (both None)."""
    if not record:
        return []
    if int(record.get("schema", 0)) != SCHEMA:
        raise ValueError("unsupported exchange record")
    rows, cell = [], 0
    for block, source, start, stop, donor in zip(
        np.asarray(record["block"]).tolist(),
        np.asarray(record["source"]).tolist(),
        np.asarray(record["start"]).tolist(),
        np.asarray(record["stop"]).tolist(),
        np.asarray(record["donor"]).tolist(),
        strict=True,
    ):
        alleles = released = None
        if donor == -1:
            next_cell = cell + stop - start
            alleles = np.asarray(record["alleles"][cell:next_cell], np.int8)
            released = np.asarray(record["released"][cell:next_cell], np.int8)
            cell = next_cell
        rows.append((block, source, start, stop, donor, alleles, released))
    return rows


def _append_panel_rows(
    panel: PreparedPanel,
    entries: Sequence[tuple[int, int, int, int, np.ndarray | None, np.ndarray | None]],
) -> PreparedPanel:
    """Append a block's exchange and splice rows in one preallocated copy (preserving sequential source/donor refs)."""
    if not entries:
        return panel
    r0 = panel.rows
    sites = panel.sites
    total = r0 + len(entries)
    if total > LEAF_ROW_CAPACITY:
        raise InvariantError("a block cannot hold more prepared rows than the int16 code of uncalled alleles")
    rel_src = np.asarray(panel.released)
    inf_src = np.asarray(panel.inference)
    alt_src = np.asarray(panel.alt_probability)
    sup_src = np.asarray(panel.support)
    released_out = np.empty((total, rel_src.shape[1]), dtype=rel_src.dtype)
    inference_out = np.empty((total, inf_src.shape[1]), dtype=inf_src.dtype)
    alt_out = np.empty((total, alt_src.shape[1]), dtype=alt_src.dtype)
    support_out = np.empty((total, sup_src.shape[1]), dtype=sup_src.dtype)
    released_out[:r0] = rel_src
    inference_out[:r0] = inf_src
    alt_out[:r0] = alt_src
    support_out[:r0] = sup_src
    for offset, (source, start, stop, donor, alleles, released) in enumerate(entries):
        cur = r0 + offset
        if donor == -1:
            alleles_arr = np.asarray(alleles, np.int8)
            released_arr = np.asarray(released, np.int8)
            if (
                alleles_arr.shape != (stop - start,)
                or released_arr.shape != alleles_arr.shape
                or not 0 <= start < stop <= sites
                or not 0 <= source < cur
            ):
                raise ValueError("exchange row needs a source row and the read and released alleles of its site range")
            released_out[cur] = released_out[source]
            released_out[cur, start:stop] = released_arr
            inference_out[cur] = inference_out[source]
            inference_out[cur, start:stop] = alleles_arr
            alt_out[cur] = alt_out[source]
            alt_out[cur, start:stop] = np.where(alleles_arr >= 0, alleles_arr, 0.5)
            support_out[cur] = support_out[source]
            support_out[cur, start:stop] = 0.0
        else:
            if not 0 <= start < stop <= sites or not (0 <= source < cur and 0 <= donor < cur):
                raise ValueError("splice row needs source and donor rows and a block-local site range")
            released_out[cur] = released_out[source]
            released_out[cur, start:stop] = released_out[donor, start:stop]
            inference_out[cur] = inference_out[source]
            inference_out[cur, start:stop] = inference_out[donor, start:stop]
            alt_out[cur] = alt_out[source]
            alt_out[cur, start:stop] = alt_out[donor, start:stop]
            support_out[cur] = support_out[source]
            support_out[cur, start:stop] = support_out[donor, start:stop]
    return replace(
        panel, released=released_out, inference=inference_out, alt_probability=alt_out, support=support_out
    )


def apply_exchange(prepared: Sequence[PreparedPanel], record: Mapping[str, Any] | None) -> tuple[PreparedPanel, ...]:
    """The completion's prepared panels with the record's exchange rows appended, in commitment order (a later row
    may use an earlier exchange row as its source or donor)."""
    panels = list(prepared)
    by_block: dict[int, list[tuple[int, int, int, int, np.ndarray | None, np.ndarray | None]]] = defaultdict(list)
    for block, source, start, stop, donor, alleles, released in exchange_rows(record):
        by_block[block].append((source, start, stop, donor, alleles, released))
    for block, entries in by_block.items():
        panels[block] = _append_panel_rows(panels[block], entries)
    return tuple(panels)


def latent_identities(
    prepared: Sequence[PreparedPanel], record: Mapping[str, Any] | None
) -> tuple[np.ndarray | None, ...]:
    """Per prepared panel of the completion: the latent identities its exchange rows give the extended panel
    (None for a panel without exchange rows); what a refinement workspace on the product's panels needs
    (ComponentWorkspace(latent=...))."""
    by_block: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)
    for block, source, start, stop, donor, _, _ in exchange_rows(record):
        by_block[block].append((source, start, stop, donor))
    latent: list[np.ndarray | None] = [None] * len(prepared)
    for block, entries in by_block.items():
        r0 = prepared[block].rows
        sites = prepared[block].sites
        arr = np.empty((r0 + len(entries), sites), dtype=np.int16)
        arr[:r0] = np.arange(r0, dtype=np.int16)[:, None]
        for offset, (source, start, stop, donor) in enumerate(entries):
            cur = r0 + offset
            arr[cur] = arr[source]
            if donor == -1:
                arr[cur, start:stop] = cur
            else:
                arr[cur, start:stop] = arr[donor, start:stop]
        latent[block] = arr
    return tuple(latent)


__all__ = [
    "SCHEMA",
    "apply_exchange",
    "empty_exchange",
    "encode_exchange",
    "exchange_component",
    "exchange_components",
    "exchange_rows",
    "has_candidates",
    "latent_identities",
]
