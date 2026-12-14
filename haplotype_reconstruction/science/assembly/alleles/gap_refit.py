"""Cavity-zipper unmasking and HMM-anchored single-carrier non-dropout gap refit.

Owns the pure scientific core of Release 4.38 Front 2, shared by:
  - M-C: post-exchange gap refit on final assembled components (stages.assembly.gap_refit), and
  - M-B: context refit on multi-block context components (science.selection.context_refit).

Algorithm (strictly 0/1 REF/ALT swap equivariant, row-order invariant, O(N * B * (K+1)^2)):
  1. Precompute baseline emissions ``em_full`` and exact code=2 (panel-mean uncalled, zero
     background magnet) emissions ``em_unc`` and ``em_self_c2`` in a single kernel pass.
  2. Seed ``unmasked = (mult >= 2)`` in Pass 0 so duplicated placeholder slots are disambiguated
     simultaneously: real multi-carrier owners and genuine local IBD blocks have Delta_own >> 0
     and immediately restore in Iteration 1, while wrong 1-carrier duplicates have
     Delta_own < -unmask_log_odds and stay unmasked.
  3. Expand the candidate frontier to adjacent blocks b +/- 1 iteratively (bounded by
     max_iterations with exact mask-digest cycle breaking) so contiguous wrong mult == 1 blocks
     inside a 1-carrier stretch also unzip cleanly. A cell (r, b) remains unmasked iff row r is
     an established founder (expected carrier mass >= established_carriers on >= 1 kept block)
     and either (Delta_own[r, b] < -unmask_log_odds and the within-block recombination mixture
     log Bayes factor Delta_mix[r, b] < 0) or (mult[r, b] >= 2 and car_mass[r, b] <
     zero_carrier_mass). Using Delta_mix[r, b] prevents minority within-block recombinant
     carriers from outvoting intact matching carriers on wide or sparse genetic blocks.
  4. Post-convergence whole-block two-sided symmetrized excess-mass rescue: if any duplicated
     cells (u_base & dup) remain unmasked after frontier convergence, jointly restore duplicate
     classes in a trial mask (u_base & ~dup, keeping mult == 1 unmasks intact), evaluate
     strictly-left L, strictly-right R, and strictly-outside whole-block cavity C symmetrized
     excess carrier masses m(i, j) = 0.5 * (M[i, j] + M[j, i]) plus whole-block Delta_own and
     Delta_mix (zero sub-bin self-leakage), rescue trapped IBD twins (C_exc >= established_carriers,
     L_exc >= rescue_flank_excess, R_exc >= rescue_flank_excess, or black-hole equivalence classes
     with max(L_exc, R_exc) >= established_carriers, all with strictly positive whole-block
     Delta_own and Delta_mix), and verify rescued cells via a bounded rescue-only relapse loop.
  5. On converged unmasked blocks only: wipe chimeric duplicate alleles to -1, compute exact
     ``site_release_marginals`` on the converged cavity weights, and release single-carrier calls
     at posterior_threshold ONLY when genuinely single-carrier dominated
     (single_carrier_min_mass <= tot_m <= single_carrier_max_mass, w_top >= single_carrier_top_weight)
     AND the dominant carrier's non-dropout log-likelihood ratio (HET_over_HOM + OPP_HOM,
     excluding HOM_over_HET deletion-shadow sites) over the replaced assembly row is strictly
     positive (> nondrop_min_llr).

Must not schedule workers, read storage or inspect process state.
Method: docs/methods/assembly.md#gap-refit.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numba import prange, types

from ....core.kernels import kernel
from ...shared.alleles import complement_calls
from ...shared.misfit import cohort_law
from ..parameters import GapRefitParameters
from .cavity import (
    CavitySubbins,
    _carrier_weights,
    _cavity_block_rescue,
    _cavity_block_stats,
    _ceil_snap,
    _copy_blocks,
    _emission_grid_blocks,
    _emission_grid_with_code2,
    block_recombination_probability,
    build_cavity_subbins,
)
from .parameters import TINY_LIKELIHOOD, SitePosteriorParameters
from .site_posterior import INFO_MULTIMODAL, guard_withholds, site_release_marginals

__all__ = [
    "UnmaskResult",
    "GapRefitResult",
    "zipper_iteration_budget",
    "component_multiplicity",
    "local_row_multiplicity",
    "cavity_zipper_unmask",
    "non_dropout_llr",
    "single_carrier_block_calls",
    "gap_refit_component",
]


@dataclass(frozen=True)
class UnmaskResult:
    """Converged cavity-zipper mask and optional converged cavity weights for one component."""

    unmasked: np.ndarray
    delta_own: np.ndarray
    carrier_mass: np.ndarray
    cavity: np.ndarray | None
    slots: np.ndarray | None
    iterations: int
    subbins: CavitySubbins | None = None
    sub_carrier_mass: np.ndarray | None = None


@dataclass(frozen=True)
class GapRefitResult:
    """Output of cavity-zipper unmasking + single-carrier non-dropout refit for one component.

    ``unmasked`` bool[K, B] marks unmasked (founder, block) cells; ``nondrop_passed`` bool[K, B] marks
    unmasked cells whose dominant single carrier cleared the non-dropout LLR gate (even if every site in
    that cell remained uncalled due to multimodality, posterior threshold, or shell guarding);
    ``called_counts`` int64[K, B] counts released single-carrier site calls per cell; ``recovered`` marks
    unmasked cells that cleared the non-dropout gate and released at least one site call.
    """

    unmasked: np.ndarray
    nondrop_passed: np.ndarray
    nondrop_llr: np.ndarray
    delta_own: np.ndarray
    carrier_mass: np.ndarray
    calls: np.ndarray
    posterior_alt: np.ndarray
    called_counts: np.ndarray
    iterations: int

    @property
    def recovered(self) -> np.ndarray:
        """bool[K, B]: unmasked (founder, block) cells that passed non-dropout and released at least one call."""
        return self.unmasked & self.nondrop_passed & (self.called_counts > 0)


def zipper_iteration_budget(
    block_intervals_morgans: np.ndarray,
    parameters: GapRefitParameters = GapRefitParameters(),
    *,
    max_iterations: int | None = None,
) -> int:
    """Morgan-scaled cavity-zipper frontier iteration budget clamped to ``[min, max]`` prepared blocks.

    When ``max_iterations`` (or ``parameters.max_iterations``) is an explicit integer, returns
    ``max(0, int(explicit_cap))``. When ``None`` (default), computes
    ``ceil(zipper_reach_morgans / median_block_morgans)`` clamped to
    ``[zipper_min_iterations, zipper_max_iterations]`` (default 0.05 M = 5.0 cM clamped to [10, 40]),
    falling back cleanly to ``zipper_max_iterations`` on a ``0 cM`` coldspot (``median <= 0``).
    """
    explicit_cap = parameters.max_iterations if max_iterations is None else max_iterations
    if explicit_cap is not None:
        return max(0, int(explicit_cap))
    reach = float(parameters.zipper_reach_morgans)
    min_iters = max(1, int(parameters.zipper_min_iterations))
    max_iters = max(min_iters, int(parameters.zipper_max_iterations))
    if reach <= 0.0:
        return min_iters
    iv = np.asarray(block_intervals_morgans, dtype=np.float64)
    if iv.size == 0:
        return min_iters
    med = float(np.median(np.maximum(iv, 0.0)))
    if med <= 0.0:
        return max_iters
    raw = _ceil_snap(reach / med)
    return int(min(max_iters, max(min_iters, raw)))


def _aggregate_subbin_stats(
    car_mass_sub: np.ndarray,
    delta_own_sub: np.ndarray,
    delta_mix_sub: np.ndarray,
    sub_starts: np.ndarray,
    sub_stops: np.ndarray,
    block_sub_starts: np.ndarray,
    block_sub_stops: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate sub-bin cavity stats to whole-block level: site-weighted mean carrier mass,
    summed ``delta_own`` and summed ``delta_mix``."""
    k = int(car_mass_sub.shape[0])
    n_blk = int(len(block_sub_starts))
    if car_mass_sub.shape[1] == n_blk:
        return car_mass_sub, delta_own_sub, delta_mix_sub
    car_mass = np.zeros((k, n_blk), dtype=np.float64)
    delta_own = np.zeros((k, n_blk), dtype=np.float64)
    delta_mix = np.zeros((k, n_blk), dtype=np.float64)
    for b in range(n_blk):
        s0, s1 = int(block_sub_starts[b]), int(block_sub_stops[b])
        if s0 >= s1:
            continue
        if s1 - s0 == 1:
            car_mass[:, b] = car_mass_sub[:, s0]
            delta_own[:, b] = delta_own_sub[:, s0]
            delta_mix[:, b] = delta_mix_sub[:, s0]
        else:
            w_sub = (sub_stops[s0:s1] - sub_starts[s0:s1]).astype(np.float64)
            w_tot = float(w_sub.sum())
            car_mass[:, b] = (car_mass_sub[:, s0:s1] * w_sub[None, :]).sum(axis=1) / max(w_tot, 1.0)
            delta_own[:, b] = delta_own_sub[:, s0:s1].sum(axis=1)
            delta_mix[:, b] = delta_mix_sub[:, s0:s1].sum(axis=1)
    return car_mass, delta_own, delta_mix


def _aggregate_subbin_slots(
    slots_sub: np.ndarray,
    block_sub_starts: np.ndarray,
    block_sub_stops: np.ndarray,
) -> np.ndarray:
    """Aggregate per-sub-bin MAP background copy counts ``int8[N, B_sub]`` to per-block ``int8[N, B]`` by max."""
    n = int(slots_sub.shape[0])
    n_blk = int(len(block_sub_starts))
    if slots_sub.shape[1] == n_blk:
        return slots_sub
    out = np.zeros((n, n_blk), dtype=np.int8)
    for b in range(n_blk):
        s0, s1 = int(block_sub_starts[b]), int(block_sub_stops[b])
        if s0 < s1:
            out[:, b] = slots_sub[:, s0] if (s1 - s0 == 1) else slots_sub[:, s0:s1].max(axis=1)
    return out


def component_multiplicity(rows: np.ndarray) -> np.ndarray:
    """int64[K, B]: multiplicity of each founder's prepared-row index within each component block."""
    rows = np.asarray(rows, dtype=np.int64)
    founders, blocks = rows.shape
    mult = np.ones((founders, blocks), dtype=np.int64)
    for b in range(blocks):
        col = rows[:, b]
        # Prepared row IDs are small non-negative integers; bincount is O(K + R_b).
        max_id = int(col.max()) if founders else -1
        if max_id >= 0:
            counts = np.bincount(col, minlength=max_id + 1)
            mult[:, b] = counts[col]
    return mult


def local_row_multiplicity(h: np.ndarray, starts: np.ndarray, stops: np.ndarray) -> np.ndarray:
    """int64[K, B]: multiplicity of identical called allele slices within each block of ``h``.

    Rows with no called sites in a block receive multiplicity 1 (already uncalled: nothing to unmask).
    Strictly invariant to row ordering and 0/1 REF/ALT swaps.
    """
    h = np.asarray(h, dtype=np.int8)
    founders = h.shape[0]
    blocks = len(starts)
    mult = np.ones((founders, blocks), dtype=np.int64)
    if founders < 2 or blocks == 0:
        return mult
    for b in range(blocks):
        lo, hi = int(starts[b]), int(stops[b])
        block_rows = np.ascontiguousarray(h[:, lo:hi])
        counts: dict[bytes, int] = {}
        keys: list[bytes | None] = [None] * founders
        for r in range(founders):
            if np.any(block_rows[r] >= 0):
                key = block_rows[r].tobytes()
                keys[r] = key
                counts[key] = counts.get(key, 0) + 1
        for r in range(founders):
            key = keys[r]
            if key is not None:
                mult[r, b] = counts[key]
    return mult


def _allele_class_ids(
    h_inf: np.ndarray,
    starts: np.ndarray,
    stops: np.ndarray,
    active_blocks: np.ndarray,
    active_rows: np.ndarray | None = None,
) -> np.ndarray:
    """int64[K, B]: equivalence class IDs (>= 0) grouping identical called allele rows (size >= 2)
    per active block; all-uncalled (-1) rows, singletons, and rows excluded by ``active_rows``
    (e.g. ``~trial`` rows masked to -1 in the rescue trial pass) receive -1.

    Strictly invariant to 0/1 REF/ALT swaps, founder-row permutations (consumers test class equality
    only), and chromosome mirror reversal.
    """
    h = np.asarray(h_inf, dtype=np.int8)
    founders = int(h.shape[0])
    blocks = int(len(starts))
    class_id = np.full((founders, blocks), -1, dtype=np.int64)
    if founders < 2 or blocks == 0:
        return class_id
    row_mask = None if active_rows is None else np.asarray(active_rows, dtype=np.bool_)
    for b in np.flatnonzero(active_blocks):
        b_int = int(b)
        lo, hi = int(starts[b_int]), int(stops[b_int])
        block_rows = np.ascontiguousarray(h[:, lo:hi], dtype=np.int8)
        groups: dict[bytes, list[int]] = {}
        for r in range(founders):
            if row_mask is not None and not bool(row_mask[r, b_int]):
                continue
            if np.any(block_rows[r] >= 0):
                key = block_rows[r].tobytes()
                groups.setdefault(key, []).append(r)
        cid = 0
        for members in groups.values():
            if len(members) >= 2:
                for r in members:
                    class_id[r, b_int] = cid
                cid += 1
    return class_id


@kernel(
    overloads=(
        (
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.int64,
            types.int64,
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    parallel=True,
    nogil=True,
)
def _refit_block_sites(gl, observed, cavity_b, cohort, start, stop, settings):
    """Evaluate exact/core site_release_marginals across sites [start, stop) of one block in parallel."""
    k = cavity_b.shape[1] - 1
    length = stop - start
    q_blk = np.full((k, length), 0.5)
    shell_blk = np.zeros((k, length))
    multi_blk = np.zeros(length, dtype=np.bool_)
    for off in prange(length):
        site = start + off
        q, _cnt, _mass, shell, info, _bnd, _ins = site_release_marginals(
            gl[:, site], observed[:, site], cavity_b, cohort[:, site], settings
        )
        q_blk[:, off] = q
        shell_blk[:, off] = shell
        multi_blk[off] = info[INFO_MULTIMODAL] != 0
    return q_blk, shell_blk, multi_blk


def _fill_masked_emissions(
    h_inf: np.ndarray,
    unmasked: np.ndarray,
    em_full: np.ndarray,
    gl: np.ndarray,
    observed: np.ndarray,
    law: np.ndarray,
    starts: np.ndarray,
    stops: np.ndarray,
    out: np.ndarray,
) -> None:
    """Populate ``out`` with log emissions for ``h_inf`` masked by ``unmasked`` using zero 4D temporaries."""
    dirty_mask = np.any(unmasked, axis=0)
    clean_blocks = np.ascontiguousarray(np.flatnonzero(~dirty_mask), dtype=np.int64)
    dirty_blocks = np.ascontiguousarray(np.flatnonzero(dirty_mask), dtype=np.int64)
    if len(clean_blocks):
        _copy_blocks(em_full, out, clean_blocks)
    if len(dirty_blocks):
        h_work = np.array(h_inf, dtype=np.int8, copy=True)
        for b in dirty_blocks:
            lo, hi = int(starts[b]), int(stops[b])
            for r in np.flatnonzero(unmasked[:, b]):
                h_work[r, lo:hi] = -1
        _emission_grid_blocks(h_work, gl, observed, law, starts, stops, dirty_blocks, out)


def cavity_zipper_unmask(
    h_inf: np.ndarray,
    mult: np.ndarray,
    gl: np.ndarray,
    observed: np.ndarray,
    cohort: np.ndarray | None,
    starts: np.ndarray,
    stops: np.ndarray,
    intervals_morgans: np.ndarray,
    rate: float,
    unknown_mass: float,
    parameters: GapRefitParameters = GapRefitParameters(),
    *,
    return_cavity: bool = True,
    claim_threads: Callable[[], object] = lambda: None,
    site_morgans: np.ndarray | None = None,
    subbins: CavitySubbins | None = None,
) -> UnmaskResult:
    """Run iterative cavity-zipper unmasking on one assembled component.

    Memory stays strictly O(N * B_sub * (K+1)^2) using at most two 4D arrays (``em_full`` and ``cav``).
    When ``site_morgans`` (or ``subbins``) is provided, blocks wider than ``cavity_max_bin_morgans``
    (default 0.005 M = 0.50 cM) are subdivided symmetrically into equal-Morgan sub-bins with exact
    own-span ``rho_b`` while masking decisions stay strictly at the whole-block level so duplicate
    rows never self-leak across sub-bins inside a duplicated block. Iteration reach scales in Morgans
    via ``zipper_iteration_budget`` (default 0.05 M = 5.0 cM clamped to [10, 40] blocks).
    When no block has multiplicity >= 2 (or B < 2 / K < 1 / N == 0), returns immediately with zero
    unmasked cells (and ``cavity=None``).
    """
    h_inf = np.ascontiguousarray(h_inf, dtype=np.int8)
    mult = np.asarray(mult, dtype=np.int64)
    starts = np.ascontiguousarray(starts, dtype=np.int64)
    stops = np.ascontiguousarray(stops, dtype=np.int64)
    intervals_morgans = np.ascontiguousarray(intervals_morgans, dtype=np.float64)
    k = int(h_inf.shape[0])
    bins = int(len(starts))
    n = int(gl.shape[0])

    if bins < 2 or k < 1 or n == 0 or not np.any(mult >= 2):
        return UnmaskResult(
            unmasked=np.zeros((k, bins), dtype=np.bool_),
            delta_own=np.zeros((k, bins), dtype=np.float64),
            carrier_mass=np.zeros((k, bins), dtype=np.float64),
            cavity=None,
            slots=None,
            iterations=0,
            subbins=subbins,
            sub_carrier_mass=None,
        )

    if subbins is None and site_morgans is not None:
        subbins = build_cavity_subbins(
            starts, stops, site_morgans, max_bin_morgans=float(parameters.cavity_max_bin_morgans)
        )

    if subbins is not None:
        sub_starts = subbins.starts
        sub_stops = subbins.stops
        sub_to_block = subbins.sub_to_block
        blk_sub_starts = subbins.block_sub_starts
        blk_sub_stops = subbins.block_sub_stops
        sub_intervals = subbins.intervals_morgans
        sub_spans: np.ndarray | None = subbins.spans_morgans
        block_intervals = subbins.block_intervals_morgans
    else:
        sub_starts = starts
        sub_stops = stops
        sub_to_block = np.arange(bins, dtype=np.int64)
        blk_sub_starts = np.arange(bins, dtype=np.int64)
        blk_sub_stops = np.arange(1, bins + 1, dtype=np.int64)
        sub_intervals = intervals_morgans
        sub_spans = None
        block_intervals = intervals_morgans

    n_sub = int(len(sub_starts))
    is_identity = (n_sub == bins) and bool(np.array_equal(sub_to_block, np.arange(bins, dtype=np.int64)))

    gl = np.require(gl, dtype=np.float64, requirements=("C", "W"))
    observed = np.require(observed, dtype=np.bool_, requirements=("C", "W"))
    law = cohort_law(cohort, gl.shape[:2], copy=False)

    claim_threads()
    em_full, em_unc, em_self_c2 = _emission_grid_with_code2(h_inf, gl, observed, law, sub_starts, sub_stops)
    cav = np.empty_like(em_full)

    unmasked = np.ascontiguousarray(mult >= 2, dtype=np.bool_)
    seen_masks: set[bytes] = set()
    converged_iters = 0
    delta_own = np.zeros((k, bins), dtype=np.float64)
    car_mass = np.zeros((k, bins), dtype=np.float64)
    cm_sub = np.zeros((k, n_sub), dtype=np.float64)
    slots_sub: np.ndarray | None = None
    cav_mask_key: bytes | None = None

    unmask_threshold = -float(parameters.unmask_log_odds)
    established_floor = float(parameters.established_carriers)
    zero_mass_cap = float(parameters.zero_carrier_mass)
    count_band = float(parameters.background_count_band)
    max_iters = zipper_iteration_budget(block_intervals, parameters)
    dup = mult >= 2
    sub_recomb = block_recombination_probability(sub_intervals, float(rate), n_sub, spans_morgans=sub_spans)

    for it in range(max_iters):
        key = unmasked.tobytes()
        if key in seen_masks:
            break
        seen_masks.add(key)
        converged_iters = it + 1

        unm_sub = unmasked if is_identity else np.ascontiguousarray(unmasked[:, sub_to_block], dtype=np.bool_)
        claim_threads()
        _fill_masked_emissions(h_inf, unm_sub, em_full, gl, observed, law, sub_starts, sub_stops, cav)
        claim_threads()
        slots_sub = _carrier_weights(cav, sub_intervals, float(rate), float(unknown_mass), count_band)
        cav_mask_key = key

        claim_threads()
        cm_sub, do_sub, dm_sub = _cavity_block_stats(cav, em_full, em_unc, em_self_c2, sub_recomb)
        if is_identity:
            car_mass, delta_own, delta_mix = cm_sub, do_sub, dm_sub
        else:
            car_mass, delta_own, delta_mix = _aggregate_subbin_stats(
                cm_sub, do_sub, dm_sub, sub_starts, sub_stops, blk_sub_starts, blk_sub_stops
            )

        established = np.any((~unmasked) & (car_mass >= established_floor), axis=1)
        cand = dup | unmasked
        cand[:, 1:] |= unmasked[:, :-1]
        cand[:, :-1] |= unmasked[:, 1:]
        hurt = (delta_own < unmask_threshold) & (delta_mix < 0.0)
        new_unmasked = cand & established[:, None] & (hurt | (dup & (car_mass < zero_mass_cap)))
        if np.array_equal(new_unmasked, unmasked):
            break
        unmasked = new_unmasked

    # Post-convergence whole-block two-sided symmetrized excess-mass rescue for trapped IBD twins
    # and black-hole equivalence classes, followed by bounded rescue-only verification.
    u_base = unmasked
    cand_rescue = u_base & dup
    if max_iters > 0 and np.any(cand_rescue):
        active_blocks = np.ascontiguousarray(np.any(cand_rescue, axis=0), dtype=np.bool_)
        trial = u_base & (~dup)
        class_id = _allele_class_ids(h_inf, starts, stops, active_blocks, active_rows=~trial)
        if np.any(class_id >= 0):
            if np.any(trial):
                trial_sub = trial if is_identity else np.ascontiguousarray(trial[:, sub_to_block], dtype=np.bool_)
                # Invalidate cav_mask_key before overwriting cav with trial emissions so the final
                # sync block always restores cav/slots_sub/stats for the returned mask if nothing rescues.
                cav_mask_key = None
                claim_threads()
                _fill_masked_emissions(h_inf, trial_sub, em_full, gl, observed, law, sub_starts, sub_stops, cav)
                rescue_log_em = cav
            else:
                # Empty trial mask equals unmasked baseline emissions: read em_full directly so cav
                # and cav_mask_key remain valid and no redundant 4D copy or final rebuild is needed.
                rescue_log_em = em_full
            claim_threads()
            l_exc, r_exc, c_exc, do_wb, dm_wb = _cavity_block_rescue(
                rescue_log_em,
                em_full,
                em_unc,
                em_self_c2,
                sub_recomb,
                sub_intervals,
                float(rate),
                float(unknown_mass),
                np.require(blk_sub_starts, dtype=np.int64, requirements=("C", "W")),
                np.require(blk_sub_stops, dtype=np.int64, requirements=("C", "W")),
                active_blocks,
                class_id,
            )
            converged_iters += 1

            is_bh = np.zeros((k, bins), dtype=np.bool_)
            for b in np.flatnonzero(active_blocks):
                col = class_id[:, b]
                max_cid = int(col.max())
                for cid_val in range(max_cid + 1):
                    members = np.flatnonzero(col == cid_val)
                    if len(members) >= 2 and bool(np.all(u_base[members, b])):
                        is_bh[members, b] = True

            flank_excess = float(parameters.rescue_flank_excess)
            ok_lr = (l_exc >= flank_excess) & (r_exc >= flank_excess)
            ok_bh = is_bh & (np.maximum(l_exc, r_exc) >= established_floor)
            rescued = (
                cand_rescue
                & (class_id >= 0)
                & (c_exc >= established_floor)
                & (ok_lr | ok_bh)
                & (do_wb > 0.0)
                & (dm_wb > 0.0)
            )
            if np.any(rescued):
                u_cur = u_base & (~rescued)
                for _ in range(max_iters):
                    key_v = u_cur.tobytes()
                    unm_sub = u_cur if is_identity else np.ascontiguousarray(u_cur[:, sub_to_block], dtype=np.bool_)
                    claim_threads()
                    _fill_masked_emissions(h_inf, unm_sub, em_full, gl, observed, law, sub_starts, sub_stops, cav)
                    claim_threads()
                    slots_sub = _carrier_weights(cav, sub_intervals, float(rate), float(unknown_mass), count_band)
                    cav_mask_key = key_v
                    converged_iters += 1

                    claim_threads()
                    cm_sub, do_sub, dm_sub = _cavity_block_stats(cav, em_full, em_unc, em_self_c2, sub_recomb)
                    if is_identity:
                        car_mass, delta_own, delta_mix = cm_sub, do_sub, dm_sub
                    else:
                        car_mass, delta_own, delta_mix = _aggregate_subbin_stats(
                            cm_sub, do_sub, dm_sub, sub_starts, sub_stops, blk_sub_starts, blk_sub_stops
                        )

                    est_v = np.any((~u_cur) & (car_mass >= established_floor), axis=1)
                    hurt_v = (delta_own < unmask_threshold) & (delta_mix < 0.0)
                    relapse = rescued & (~u_cur) & est_v[:, None] & (hurt_v | (car_mass < zero_mass_cap))
                    if not np.any(relapse):
                        break
                    u_cur = u_cur | relapse
                unmasked = u_cur

    # Recompute final cavity stats whenever the loop exited before evaluating the returned mask
    # (cycle break, max_iterations, or rescue trial overwriting cav), keeping delta_own/car_mass
    # consistent regardless of return_cavity.
    final_key = unmasked.tobytes()
    if cav_mask_key != final_key:
        unm_sub = unmasked if is_identity else np.ascontiguousarray(unmasked[:, sub_to_block], dtype=np.bool_)
        claim_threads()
        _fill_masked_emissions(h_inf, unm_sub, em_full, gl, observed, law, sub_starts, sub_stops, cav)
        claim_threads()
        slots_sub = _carrier_weights(cav, sub_intervals, float(rate), float(unknown_mass), count_band)
        claim_threads()
        cm_sub, do_sub, dm_sub = _cavity_block_stats(cav, em_full, em_unc, em_self_c2, sub_recomb)
        if is_identity:
            car_mass, delta_own = cm_sub, do_sub
        else:
            car_mass, delta_own, _delta_mix = _aggregate_subbin_stats(
                cm_sub, do_sub, dm_sub, sub_starts, sub_stops, blk_sub_starts, blk_sub_stops
            )

    if not return_cavity:
        return UnmaskResult(unmasked, delta_own, car_mass, None, None, converged_iters, subbins=subbins)

    assert slots_sub is not None
    slots = slots_sub if is_identity else _aggregate_subbin_slots(slots_sub, blk_sub_starts, blk_sub_stops)
    return UnmaskResult(
        unmasked,
        delta_own,
        car_mass,
        cav,
        slots,
        converged_iters,
        subbins=subbins,
        sub_carrier_mass=cm_sub,
    )


def non_dropout_llr(
    gl_s: np.ndarray,
    obs_s: np.ndarray,
    q_r: np.ndarray,
    multi_blk: np.ndarray,
    orig_row: np.ndarray,
    partner_row: np.ndarray | None,
    nondrop_posterior: float,
) -> float:
    """Strictly 0/1 REF/ALT-equivariant non-dropout log-likelihood ratio against ``orig_row``.

    Sums log-likelihood gains of the dominant carrier on observed, non-multimodal sites where
    ``max(q_r, 1 - q_r) >= nondrop_posterior`` and the refitted call differs from ``orig_row``,
    excluding allelic-dropout / deletion-shadow sites (``HOM_over_HET``, where the refitted call
    matches ``partner_row`` while ``orig_row`` differed from ``partner_row``).
    """
    thr = float(nondrop_posterior)
    alt_high = q_r >= thr
    ref_high = (1.0 - q_r) >= thr
    valid = obs_s & (orig_row >= 0) & (~multi_blk) & (alt_high | ref_high)
    if partner_row is not None:
        valid &= partner_row >= 0
    if not np.any(valid):
        return 0.0
    lgl = np.log(np.maximum(gl_s, TINY_LIKELIHOOD))
    nd_llr = 0.0
    for off in np.flatnonzero(valid):
        c_a = 1 if alt_high[off] else 0
        o_a = int(orig_row[off])
        if c_a == o_a:
            continue
        if partner_row is None:
            nd_llr += float(lgl[off, 2 * c_a] - lgl[off, 2 * o_a])
        else:
            pa = int(partner_row[off])
            if c_a == pa and o_a != pa:
                continue
            nd_llr += float(lgl[off, c_a + pa] - lgl[off, o_a + pa])
    return nd_llr


def _hom_over_het_llr(
    gl_s: np.ndarray,
    obs_s: np.ndarray,
    multi_blk: np.ndarray,
) -> float:
    """Strictly 0/1 REF/ALT-equivariant homozygous-over-heterozygous LLR for a (r, r) single carrier.

    Evaluates ``max(lgl[0], lgl[2]) - lgl[1]`` across all observed non-multimodal sites so balanced
    heterozygous sites (``q_r == 0.5``) are properly penalized rather than dropped.
    """
    valid = obs_s & (~multi_blk)
    if not np.any(valid):
        return 0.0
    lgl = np.log(np.maximum(gl_s[valid], TINY_LIKELIHOOD))
    return float(np.sum(np.maximum(lgl[:, 0], lgl[:, 2]) - lgl[:, 1]))


def single_carrier_block_calls(
    h_inf_blk: np.ndarray,
    unmasked_blk: np.ndarray,
    gl_blk: np.ndarray,
    obs_blk: np.ndarray,
    cav_b: np.ndarray,
    q_blk: np.ndarray,
    shell_blk: np.ndarray,
    multi_blk: np.ndarray,
    settings: np.ndarray,
    parameters: GapRefitParameters = GapRefitParameters(),
    *,
    posterior_threshold: float | None = None,
    intact_blk: np.ndarray | None = None,
    sub_starts: np.ndarray | None = None,
    sub_stops: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the 1-carrier dominance and non-dropout gates for unmasked (and optional intact) rows.

    Accepts either a single-bin cavity slice ``cav_b`` of shape ``(N, K+1, K+1)`` covering the whole
    block ``[0, L_b)`` or a sub-binned slice of shape ``(N, M_sub, K+1, K+1)`` paired with block-relative
    ``sub_starts`` / ``sub_stops`` (`int64[M_sub]`). In sub-binned mode, single-carrier dominance is
    evaluated per sub-bin and contiguous sub-bin runs sharing the same dominant carrier are aggregated
    for ``non_dropout_llr`` so short sub-bins retain power while mid-block carrier switches cannot
    contaminate one another.

    Unmasked rows (``unmasked_blk[r]``) are scored by non-dropout LLR against ``h_inf_blk[r]``.
    Optional already-intact rows (``intact_blk[r]`` and not ``unmasked_blk[r]``) are scored by
    heterozygous non-dropout LLR against the dominant carrier's partner row (or homozygous-over-het
    LLR when carried homozygously ``(r, r)``), allowing subsequent context-refit rounds to keep
    witnessing established single-carrier rows without admitting deletion shadows.

    Returns ``(calls int8[K, L_b], passed bool[K], nd_llr float64[K], called_counts int64[K])`` where
    entries for unscored rows are -1 / False / 0.0 / 0.
    """
    k, length = h_inf_blk.shape
    thr = float(parameters.posterior_threshold if posterior_threshold is None else posterior_threshold)
    min_m = float(parameters.single_carrier_min_mass)
    max_m = float(parameters.single_carrier_max_mass)
    top_w = float(parameters.single_carrier_top_weight)
    nd_p = float(parameters.nondrop_posterior)
    nd_min = float(parameters.nondrop_min_llr)

    calls = np.full((k, length), -1, dtype=np.int8)
    passed = np.zeros(k, dtype=np.bool_)
    nd_llrs = np.zeros(k, dtype=np.float64)
    called_counts = np.zeros(k, dtype=np.int64)
    if gl_blk.shape[0] == 0:
        return calls, passed, nd_llrs, called_counts

    intact_mask = (
        np.zeros(k, dtype=np.bool_)
        if intact_blk is None
        else (np.asarray(intact_blk, dtype=np.bool_) & (~unmasked_blk))
    )
    active_rows = np.flatnonzero(unmasked_blk | intact_mask)
    if len(active_rows) == 0:
        return calls, passed, nd_llrs, called_counts

    if cav_b.ndim == 3:
        cav_sub = cav_b[:, None, :, :]
        s_starts = np.array([0], dtype=np.int64)
        s_stops = np.array([length], dtype=np.int64)
    elif cav_b.ndim == 4:
        cav_sub = cav_b
        if sub_starts is None or sub_stops is None:
            raise ValueError("sub_starts and sub_stops must be provided when cav_b has 4 dimensions")
        s_starts = np.asarray(sub_starts, dtype=np.int64)
        s_stops = np.asarray(sub_stops, dtype=np.int64)
        if len(s_starts) != cav_sub.shape[1] or len(s_stops) != cav_sub.shape[1]:
            raise ValueError("sub_starts and sub_stops lengths must match cav_b.shape[1]")
    else:
        raise ValueError(f"cav_b must be 3D or 4D, got shape {cav_b.shape}")

    m_sub = int(cav_sub.shape[1])
    if m_sub == 0:
        return calls, passed, nd_llrs, called_counts

    # Per-sample, per-sub-bin marginal carrier weight w_r[n, u, r].
    w_r = (
        cav_sub[:, :, :k, :].sum(axis=3)
        + cav_sub[:, :, :, :k].sum(axis=2)
        - np.diagonal(cav_sub, axis1=2, axis2=3)[:, :, :k]
    )

    for r in active_rows:
        is_intact = bool(intact_mask[r])
        dom_sample = [-1] * m_sub
        dom_partners: list[tuple[int, ...]] = [()] * m_sub
        for u in range(m_sub):
            w_s = w_r[:, u, r]
            w_top = float(np.max(w_s))
            tot_m = float(w_s.sum())
            if tot_m < min_m or tot_m > max_m or w_top < top_w:
                continue
            top_samples = np.flatnonzero(w_s == w_top)
            if len(top_samples) != 1:
                continue
            s_top = int(top_samples[0])
            w_rj_s = cav_sub[s_top, u, r, :] + cav_sub[s_top, u, :, r]
            w_rj_s[r] = cav_sub[s_top, u, r, r]
            # Score every partner tied for the maximum flanking cavity weight and take the conservative
            # minimum non-dropout LLR so exact partner ties stay strictly row-permutation invariant and
            # 0/1 REF/ALT swap equivariant. Unknown or unmasked partners cannot clear deletion-shadow checks.
            p_max = float(np.max(w_rj_s))
            tied = np.flatnonzero(w_rj_s == p_max)
            if len(tied) == 0:
                continue
            partners = tuple(int(p_raw) for p_raw in tied)
            if any(p >= k or (p != r and bool(unmasked_blk[p])) for p in partners):
                continue
            dom_sample[u] = s_top
            dom_partners[u] = partners

        passed_llrs: list[float] = []
        failed_llrs: list[float] = []
        count = 0
        i = 0
        while i < m_sub:
            s_top = dom_sample[i]
            if s_top < 0:
                i += 1
                continue
            j = i + 1
            while j < m_sub and dom_sample[j] == s_top:
                j += 1

            run_nd_llr = 0.0
            for u in range(i, j):
                u_lo, u_hi = int(s_starts[u]), int(s_stops[u])
                u_llr = float("inf")
                for p in dom_partners[u]:
                    if is_intact:
                        if p != r:
                            # Intersect the partner's assembly row with its current refit posterior so a
                            # stale error in h_inf_blk[p] cannot masquerade as HET_over_HOM evidence.
                            p_alt = (h_inf_blk[p, u_lo:u_hi] == 1) & (q_blk[p, u_lo:u_hi] >= nd_p)
                            p_ref = (h_inf_blk[p, u_lo:u_hi] == 0) & ((1.0 - q_blk[p, u_lo:u_hi]) >= nd_p)
                            p_row = np.where(p_alt, 1, np.where(p_ref, 0, -1)).astype(np.int8)
                            p_llr = non_dropout_llr(
                                gl_blk[s_top, u_lo:u_hi],
                                obs_blk[s_top, u_lo:u_hi],
                                q_blk[r, u_lo:u_hi],
                                multi_blk[u_lo:u_hi],
                                p_row,
                                p_row,
                                nd_p,
                            )
                        else:
                            p_llr = _hom_over_het_llr(
                                gl_blk[s_top, u_lo:u_hi], obs_blk[s_top, u_lo:u_hi], multi_blk[u_lo:u_hi]
                            )
                    else:
                        p_row = h_inf_blk[p, u_lo:u_hi] if p != r else None
                        p_llr = non_dropout_llr(
                            gl_blk[s_top, u_lo:u_hi],
                            obs_blk[s_top, u_lo:u_hi],
                            q_blk[r, u_lo:u_hi],
                            multi_blk[u_lo:u_hi],
                            h_inf_blk[r, u_lo:u_hi],
                            p_row,
                            nd_p,
                        )
                    if p_llr < u_llr:
                        u_llr = p_llr
                run_nd_llr += u_llr

            if run_nd_llr > nd_min:
                passed[r] = True
                passed_llrs.append(run_nd_llr)
                for u in range(i, j):
                    u_lo, u_hi = int(s_starts[u]), int(s_stops[u])
                    for off in range(u_lo, u_hi):
                        if multi_blk[off]:
                            continue
                        qi = float(q_blk[r, off])
                        if qi >= thr or (1.0 - qi) >= thr:
                            if not guard_withholds(qi, float(shell_blk[r, off]), thr, settings):
                                calls[r, off] = 1 if qi >= thr else 0
                                count += 1
            else:
                failed_llrs.append(run_nd_llr)
            i = j

        if passed_llrs:
            nd_llrs[r] = float(sum(passed_llrs)) if nd_min >= 0.0 else float(max(passed_llrs))
        elif failed_llrs:
            nd_llrs[r] = float(max(failed_llrs))
        called_counts[r] = count

    return calls, passed, nd_llrs, called_counts


def _is_owned_c_float64(arr: np.ndarray | None) -> bool:
    """True when ``arr`` is an independent, writeable, C-contiguous float64 ndarray safe to mutate in place."""
    return (
        isinstance(arr, np.ndarray)
        and arr.dtype == np.float64
        and arr.flags.c_contiguous
        and arr.flags.writeable
        and arr.flags.owndata
        and arr.base is None
    )


def _reverse_last_axis_inplace(arr: np.ndarray) -> None:
    """Reverse the last axis of a 3D float64 array ``(N, L, W)`` in place using O(L) scratch."""
    width = arr.shape[-1]
    if width <= 1 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return
    half = width // 2
    scratch = np.empty(arr.shape[1], dtype=arr.dtype)
    for n in range(arr.shape[0]):
        row = arr[n]
        for k_idx in range(half):
            opp = width - 1 - k_idx
            np.copyto(scratch, row[:, k_idx])
            np.copyto(row[:, k_idx], row[:, opp])
            np.copyto(row[:, opp], scratch)


def gap_refit_component(
    h_inf: np.ndarray,
    h_rel: np.ndarray,
    mult: np.ndarray,
    gl: np.ndarray,
    observed: np.ndarray,
    cohort: np.ndarray | None,
    starts: np.ndarray,
    stops: np.ndarray,
    intervals_morgans: np.ndarray,
    rate: float,
    unknown_mass: float,
    parameters: GapRefitParameters = GapRefitParameters(),
    *,
    reverse: bool = False,
    search_alleles_reversed: bool = False,
    claim_threads: Callable[[], object] = lambda: None,
    site_morgans: np.ndarray | None = None,
    owns_gl: bool = False,
    owns_cohort: bool = False,
) -> GapRefitResult:
    """Run cavity-zipper unmasking + 1-carrier non-dropout refit on one assembled component.

    Unmasked cells wipe ``h_rel`` to -1 and release 1-carrier calls only where single-carrier
    dominance and strictly positive non-dropout LLR hold. Non-unmasked cells retain ``h_rel``
    unchanged. When ``site_morgans`` is provided, wide blocks (> ``cavity_max_bin_morgans``) use
    symmetric equal-Morgan cavity sub-bins with exact own-span ``rho_b`` and contiguous-run
    single-carrier ``non_dropout_llr`` while unmasking decisions remain at the whole-block level.
    When ``owns_gl`` / ``owns_cohort`` is True and the corresponding argument is an independent
    writeable C-contiguous float64 ndarray (``base is None``), that buffer may be transformed in place
    to avoid duplicate ``(N, L, 3)`` / ``(N, L, 2)`` storage; read-only arrays and views are never mutated.
    Strictly 0/1 REF/ALT swap equivariant, chromosome-mirror symmetric, and row-order invariant.
    """
    h_inf = np.ascontiguousarray(h_inf, dtype=np.int8)
    h_rel = np.ascontiguousarray(h_rel, dtype=np.int8)
    mult = np.asarray(mult, dtype=np.int64)
    starts = np.ascontiguousarray(starts, dtype=np.int64)
    stops = np.ascontiguousarray(stops, dtype=np.int64)
    k, length = h_inf.shape
    bins = len(starts)

    if bins < 2 or k < 1 or gl.shape[0] == 0 or not np.any(mult >= 2):
        return GapRefitResult(
            unmasked=np.zeros((k, bins), dtype=np.bool_),
            nondrop_passed=np.zeros((k, bins), dtype=np.bool_),
            nondrop_llr=np.zeros((k, bins), dtype=np.float64),
            delta_own=np.zeros((k, bins), dtype=np.float64),
            carrier_mass=np.zeros((k, bins), dtype=np.float64),
            calls=h_rel.copy(),
            posterior_alt=np.full((k, length), 0.5, dtype=np.float64),
            called_counts=np.zeros((k, bins), dtype=np.int64),
            iterations=0,
        )

    obs_work = np.require(observed, dtype=np.bool_, requirements=("C", "W"))
    if owns_gl and _is_owned_c_float64(gl):
        gl_work = gl
        if search_alleles_reversed:
            _reverse_last_axis_inplace(gl_work)
    elif search_alleles_reversed:
        gl_work = np.array(np.asarray(gl)[..., ::-1], dtype=np.float64, order="C", copy=True)
    else:
        gl_work = np.array(gl, dtype=np.float64, order="C", copy=True)
    gl_work[~obs_work] = 1.0 / 3.0

    if cohort is None:
        law_work = cohort_law(None, gl_work.shape[:2], copy=False)
    elif not search_alleles_reversed:
        law_work = cohort_law(cohort, gl_work.shape[:2], copy=False)
    elif owns_cohort and _is_owned_c_float64(cohort):
        law_work = cohort_law(cohort, gl_work.shape[:2], copy=False)
        _reverse_last_axis_inplace(law_work)
    else:
        coh_arr = np.asarray(cohort)
        if coh_arr.shape != (*gl_work.shape[:2], 2):
            raise ValueError(f"cohort law has shape {coh_arr.shape}, expected {(*gl_work.shape[:2], 2)}")
        law_work = np.array(coh_arr[..., ::-1], dtype=np.float64, order="C", copy=True)

    h_inf_work = h_inf
    h_rel_work = h_rel
    if search_alleles_reversed:
        h_inf_work = np.ascontiguousarray(complement_calls(h_inf))
        h_rel_work = np.ascontiguousarray(complement_calls(h_rel))

    unmask = cavity_zipper_unmask(
        h_inf_work,
        mult,
        gl_work,
        obs_work,
        law_work,
        starts,
        stops,
        intervals_morgans,
        rate,
        unknown_mass,
        parameters,
        return_cavity=True,
        claim_threads=claim_threads,
        site_morgans=site_morgans,
    )

    calls = h_rel_work.copy()
    posterior_alt = np.full((k, length), 0.5, dtype=np.float64)
    nondrop_passed = np.zeros((k, bins), dtype=np.bool_)
    nondrop_llrs = np.zeros((k, bins), dtype=np.float64)
    called_counts = np.zeros((k, bins), dtype=np.int64)

    if np.any(unmask.unmasked):
        assert unmask.cavity is not None
        settings = SitePosteriorParameters().vector(reverse)
        sb_layout = unmask.subbins
        for b in np.flatnonzero(np.any(unmask.unmasked, axis=0)):
            lo, hi = int(starts[b]), int(stops[b])
            if sb_layout is None:
                s0, s1 = int(b), int(b) + 1
            else:
                s0, s1 = int(sb_layout.block_sub_starts[b]), int(sb_layout.block_sub_stops[b])
            if s1 - s0 == 1:
                cav_b = np.ascontiguousarray(unmask.cavity[:, s0], dtype=np.float64)
                claim_threads()
                q_blk, shell_blk, multi_blk = _refit_block_sites(
                    gl_work, obs_work, cav_b, law_work, lo, hi, settings
                )
                cav_arg = cav_b
                rel_starts: np.ndarray | None = None
                rel_stops: np.ndarray | None = None
            else:
                assert sb_layout is not None
                q_parts: list[np.ndarray] = []
                shell_parts: list[np.ndarray] = []
                multi_parts: list[np.ndarray] = []
                for sb in range(s0, s1):
                    sb_lo, sb_hi = int(sb_layout.starts[sb]), int(sb_layout.stops[sb])
                    cav_sb = np.ascontiguousarray(unmask.cavity[:, sb], dtype=np.float64)
                    claim_threads()
                    q_sb, shell_sb, multi_sb = _refit_block_sites(
                        gl_work, obs_work, cav_sb, law_work, sb_lo, sb_hi, settings
                    )
                    q_parts.append(q_sb)
                    shell_parts.append(shell_sb)
                    multi_parts.append(multi_sb)
                q_blk = np.concatenate(q_parts, axis=1)
                shell_blk = np.concatenate(shell_parts, axis=1)
                multi_blk = np.concatenate(multi_parts, axis=0)
                cav_arg = np.ascontiguousarray(unmask.cavity[:, s0:s1], dtype=np.float64)
                rel_starts = sb_layout.starts[s0:s1] - lo
                rel_stops = sb_layout.stops[s0:s1] - lo

            unm_blk = unmask.unmasked[:, b]
            blk_calls, blk_passed, blk_nd, blk_cnt = single_carrier_block_calls(
                h_inf_work[:, lo:hi],
                unm_blk,
                gl_work[:, lo:hi],
                obs_work[:, lo:hi],
                cav_arg,
                q_blk,
                shell_blk,
                multi_blk,
                settings,
                parameters,
                sub_starts=rel_starts,
                sub_stops=rel_stops,
            )
            for r in np.flatnonzero(unm_blk):
                calls[r, lo:hi] = blk_calls[r]
                posterior_alt[r, lo:hi] = q_blk[r]
                nondrop_passed[r, b] = blk_passed[r]
                nondrop_llrs[r, b] = blk_nd[r]
                called_counts[r, b] = blk_cnt[r]

    if search_alleles_reversed:
        calls = np.ascontiguousarray(complement_calls(calls))
        posterior_alt = 1.0 - posterior_alt

    return GapRefitResult(
        unmasked=unmask.unmasked,
        nondrop_passed=nondrop_passed,
        nondrop_llr=nondrop_llrs,
        delta_own=unmask.delta_own,
        carrier_mass=unmask.carrier_mass,
        calls=calls,
        posterior_alt=posterior_alt,
        called_counts=called_counts,
        iterations=unmask.iterations,
    )
