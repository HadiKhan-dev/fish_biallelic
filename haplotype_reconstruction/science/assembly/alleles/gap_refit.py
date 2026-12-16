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
  4. Post-convergence whole-block two-sided symmetrized excess-mass rescue (``V3b_STRICT_HURT_BH``):
     if any duplicated cells (``u_base & dup``) remain unmasked after frontier convergence, jointly
     restore duplicate classes in a trial mask (``u_base & ~dup``, keeping ``mult == 1`` unmasks
     intact), evaluate strictly-left L, strictly-right R, and exact internal-Morgan whole-block
     cavity C symmetrized excess carrier masses plus whole-block ``Delta_own``, ``Delta_mix``
     (masking already-unmasked partners via ``em_c2_c2`` for ``it >= 1``, rescue and relapse), and
     fused whole-block site-flip opposition ``pos_flip_excess``. Rescue trapped IBD twins only when
     ``C_exc >= established_carriers``, ``(L_exc >= rescue_flank_excess & R_exc >= rescue_flank_excess)``
     or black-hole ``max(L_exc, R_exc) >= established_carriers``, ``do_wb > 0``, ``dm_wb > 0``,
     ``pos_flip_excess <= unmask_log_odds``, and ``hurt_base`` cells pass the strict garbage-collector
     guard (``pos_flip_excess <= 0.0 & car_mass_base < rescue_hurt_mass_ratio * max(C_exc, 1e-6)``);
     then iterate monotone whole-block relapse verification (with wide-block whole-block cavity and
     ``pos_flip_excess`` re-check) to exact convergence.
  5. On converged unmasked blocks only: pre-filter blocks and sub-bins for single-carrier eligibility
     before running ``site_release_marginals``, wipe chimeric duplicate alleles to -1, and release
     single-carrier calls at posterior_threshold ONLY when genuinely single-carrier dominated
     (single_carrier_min_mass <= tot_m <= single_carrier_max_mass, w_top >= single_carrier_top_weight)
     AND the dominant carrier's non-dropout log-likelihood ratio (HET_over_HOM + OPP_HOM,
     excluding HOM_over_HET deletion-shadow sites) over the replaced assembly row is strictly
     positive (> nondrop_min_llr).

Must not schedule workers, read storage or inspect process state.
Method: docs/methods/assembly.md#gap-refit.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numba import get_num_threads, prange

from ....core.kernels import kernel
from ...shared.alleles import complement_calls
from ...shared.misfit import cohort_law
from ..parameters import GAP_REFIT_RESCUE_HURT_MASS_RATIO, GAP_REFIT_RESCUE_SITE_FLIP_FLOOR, GapRefitParameters
from .cavity import (
    CavitySubbins,
    _carrier_weights,
    _ceil_snap,
    _copy_blocks,
    _emission_grid_blocks,
    _emission_grid_with_code2_pair,
    _wb_rescue_engine_lanes,
    block_recombination_probability,
    build_cavity_subbins,
)
from .cavity import (
    _cavity_block_stats as _cavity_block_stats_base,
)
from .parameters import TINY_LIKELIHOOD, SitePosteriorParameters
from .site_posterior import INFO_MULTIMODAL, guard_withholds, site_release_marginals

# Defaults of GapRefitParameters.rescue_site_flip_floor / rescue_hurt_mass_ratio (v4.45.0 M-B06 Part A), re-exported
# for direct callers of the rescue kernels; meaning, units and rationale live in ``science/assembly/parameters.py``.
DEFAULT_RESCUE_SITE_FLIP_FLOOR = GAP_REFIT_RESCUE_SITE_FLIP_FLOOR
DEFAULT_RESCUE_HURT_MASS_RATIO = GAP_REFIT_RESCUE_HURT_MASS_RATIO

__all__ = [
    "DEFAULT_RESCUE_SITE_FLIP_FLOOR",
    "DEFAULT_RESCUE_HURT_MASS_RATIO",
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


def _block_allele_groups(h: np.ndarray, lo: int, hi: int, row_mask_col: np.ndarray | None = None) -> dict[bytes, list[int]]:
    """Group row indices sharing identical called (non-all-``-1``) allele slices in ``h[:, lo:hi]``."""
    block_rows = np.ascontiguousarray(h[:, lo:hi], dtype=np.int8)
    groups: dict[bytes, list[int]] = {}
    for r in range(block_rows.shape[0]):
        if row_mask_col is not None and not bool(row_mask_col[r]):
            continue
        if np.any(block_rows[r] >= 0):
            groups.setdefault(block_rows[r].tobytes(), []).append(r)
    return groups


def local_row_multiplicity(h: np.ndarray, starts: np.ndarray, stops: np.ndarray) -> np.ndarray:
    """int64[K, B]: multiplicity of identical called allele slices within each block of ``h``.

    Rows with no called sites in a block receive multiplicity 1 (already uncalled: nothing to unmask).
    Strictly invariant to row ordering and 0/1 REF/ALT swaps.
    """
    h = np.asarray(h, dtype=np.int8)
    founders, blocks = h.shape[0], len(starts)
    mult = np.ones((founders, blocks), dtype=np.int64)
    if founders < 2 or blocks == 0:
        return mult
    for b in range(blocks):
        for members in _block_allele_groups(h, int(starts[b]), int(stops[b])).values():
            mult[members, b] = len(members)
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
    founders, blocks = int(h.shape[0]), int(len(starts))
    class_id = np.full((founders, blocks), -1, dtype=np.int64)
    if founders < 2 or blocks == 0:
        return class_id
    row_mask = None if active_rows is None else np.asarray(active_rows, dtype=np.bool_)
    for b in np.flatnonzero(active_blocks):
        b_int = int(b)
        mask_col = None if row_mask is None else row_mask[:, b_int]
        cid = 0
        for members in _block_allele_groups(h, int(starts[b_int]), int(stops[b_int]), mask_col).values():
            if len(members) >= 2:
                class_id[members, b_int] = cid
                cid += 1
    return class_id


@kernel(overloads="f64[3], b[2], f64[3], f64[3], i64, i64, f64[1]", cache=True, parallel=True, nogil=True)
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


def _require_cw(arr: np.ndarray, dtype) -> np.ndarray:
    """Return a C-contiguous, writeable array of ``dtype`` (zero-copy when already C+W)."""
    return np.require(arr, dtype=dtype, requirements=("C", "W"))


def _cavity_block_stats(
    cavity: np.ndarray,
    em_full: np.ndarray,
    em_unc: np.ndarray,
    em_self_c2: np.ndarray,
    block_recomb: np.ndarray,
    *,
    em_c2_c2: np.ndarray | None = None,
    partner_unmasked_sub: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dispatch to the shared ``cavity._cavity_block_stats`` with optional A15-03 unmasked-partner code=2 masking.

    Callers pass the mask only for ``it >= 1``, the post-convergence rescue, relapse and final sync, never on Pass 0
    (where every duplicate owner is masked simultaneously and partner masking would score them against each other).
    """
    if em_c2_c2 is None or partner_unmasked_sub is None:
        return _cavity_block_stats_base(cavity, em_full, em_unc, em_self_c2, block_recomb)
    return _cavity_block_stats_base(
        cavity, em_full, em_unc, em_self_c2, block_recomb, _require_cw(partner_unmasked_sub, np.bool_), em_c2_c2
    )


def _run_wb_rescue(
    log_em: np.ndarray,
    em_full: np.ndarray,
    em_unc: np.ndarray,
    em_self_c2: np.ndarray,
    sub_recomb: np.ndarray,
    intervals_morgans: np.ndarray,
    rate: float,
    background_mass: float,
    blk_sub_starts: np.ndarray,
    blk_sub_stops: np.ndarray,
    active_blocks: np.ndarray,
    class_id: np.ndarray,
    *,
    eval_all_rows: bool,
    em_c2_c2: np.ndarray | None = None,
    partner_unmasked_sub: np.ndarray | None = None,
    sub_weights: np.ndarray | None = None,
    h_inf: np.ndarray | None = None,
    gl: np.ndarray | None = None,
    observed: np.ndarray | None = None,
    law: np.ndarray | None = None,
    sub_starts: np.ndarray | None = None,
    sub_stops: np.ndarray | None = None,
    eval_flip_mask: np.ndarray | None = None,
    site_flip_floor: float = DEFAULT_RESCUE_SITE_FLIP_FLOOR,
):
    """Dispatch the shared ``cavity._wb_rescue_engine_lanes`` in whole-block site-weighted mode (``midpoint_c=False``)."""
    n, n_sub, s, _ = log_em.shape
    k = max(0, s - 1)
    n_blk = len(blk_sub_starts)
    apply_pm = em_c2_c2 is not None and partner_unmasked_sub is not None
    c2_arr = _require_cw(em_c2_c2, np.float64) if apply_pm else np.empty((0, 0), dtype=np.float64)
    pm_arr = _require_cw(partner_unmasked_sub, np.bool_) if apply_pm else np.empty((0, 0), dtype=np.bool_)
    w_arr = _require_cw(sub_weights, np.float64) if sub_weights is not None else np.ones(n_sub, dtype=np.float64)
    has_flip = eval_flip_mask is not None and h_inf is not None and gl is not None and observed is not None and law is not None
    h_arr = _require_cw(h_inf, np.int8) if has_flip else np.empty((k, 0), dtype=np.int8)
    gl_arr = _require_cw(gl, np.float64) if has_flip else np.empty((n, 0, 3), dtype=np.float64)
    obs_arr = _require_cw(observed, np.bool_) if has_flip else np.empty((n, 0), dtype=np.bool_)
    law_arr = _require_cw(law, np.float64) if has_flip else np.empty((n, 0, 2), dtype=np.float64)
    ss_arr = _require_cw(sub_starts, np.int64) if (has_flip and sub_starts is not None) else np.zeros(n_sub, dtype=np.int64)
    se_arr = _require_cw(sub_stops, np.int64) if (has_flip and sub_stops is not None) else np.zeros(n_sub, dtype=np.int64)
    fm_arr = _require_cw(eval_flip_mask, np.bool_) if has_flip else np.zeros((k, n_blk), dtype=np.bool_)
    lanes = min(int(n), max(1, int(get_num_threads())))
    return _wb_rescue_engine_lanes(
        log_em, em_full, em_unc, em_self_c2, c2_arr, pm_arr, bool(apply_pm),
        _require_cw(sub_recomb, np.float64), w_arr, _require_cw(intervals_morgans, np.float64),
        float(rate), float(background_mass), _require_cw(blk_sub_starts, np.int64),
        _require_cw(blk_sub_stops, np.int64), _require_cw(active_blocks, np.bool_),
        _require_cw(class_id, np.int64), bool(eval_all_rows), False,
        h_arr, gl_arr, obs_arr, law_arr, ss_arr, se_arr, fm_arr, float(site_flip_floor), lanes,
    )


def _cavity_block_rescue(
    log_em: np.ndarray,
    em_full: np.ndarray,
    em_unc: np.ndarray,
    em_self_c2: np.ndarray,
    sub_recomb: np.ndarray,
    intervals_morgans: np.ndarray,
    rate: float,
    background_mass: float,
    blk_sub_starts: np.ndarray,
    blk_sub_stops: np.ndarray,
    active_blocks: np.ndarray,
    class_id: np.ndarray,
    *,
    em_c2_c2: np.ndarray | None = None,
    partner_unmasked_sub: np.ndarray | None = None,
    sub_weights: np.ndarray | None = None,
    h_inf: np.ndarray | None = None,
    gl: np.ndarray | None = None,
    observed: np.ndarray | None = None,
    law: np.ndarray | None = None,
    sub_starts: np.ndarray | None = None,
    sub_stops: np.ndarray | None = None,
    eval_flip_mask: np.ndarray | None = None,
    site_flip_floor: float = DEFAULT_RESCUE_SITE_FLIP_FLOOR,
):
    """Exact internal-Morgan whole-block rescue stats (A15-02 + A15-03 + fused site-flip opposition).

    Positional signature matches ``cavity._cavity_block_rescue`` (``log_em, em_full, ..., active_blocks,
    class_id``) so existing spies remain compatible. When ``eval_flip_mask`` is supplied, returns the
    6-tuple ``(l_exc, r_exc, c_exc, do_wb, dm_wb, pos_flip_excess)``; otherwise returns the legacy
    5-tuple ``(l_exc, r_exc, c_exc, do_wb, dm_wb)``.
    """
    out_l, out_r, out_c, _out_cm, out_do, out_dm, out_pos_flip = _run_wb_rescue(
        log_em, em_full, em_unc, em_self_c2, sub_recomb, intervals_morgans, rate, background_mass,
        blk_sub_starts, blk_sub_stops, active_blocks, class_id, eval_all_rows=False,
        em_c2_c2=em_c2_c2, partner_unmasked_sub=partner_unmasked_sub, sub_weights=sub_weights,
        h_inf=h_inf, gl=gl, observed=observed, law=law, sub_starts=sub_starts, sub_stops=sub_stops,
        eval_flip_mask=eval_flip_mask, site_flip_floor=site_flip_floor,
    )
    if eval_flip_mask is not None:
        return out_l, out_r, out_c, out_do, out_dm, out_pos_flip
    return out_l, out_r, out_c, out_do, out_dm


def _whole_block_relapse_eval(
    log_em: np.ndarray,
    em_full: np.ndarray,
    em_unc: np.ndarray,
    em_self_c2: np.ndarray,
    em_c2_c2: np.ndarray,
    partner_unmasked_sub: np.ndarray,
    sub_recomb: np.ndarray,
    sub_weights: np.ndarray,
    intervals_morgans: np.ndarray,
    rate: float,
    background_mass: float,
    blk_sub_starts: np.ndarray,
    blk_sub_stops: np.ndarray,
    active_blocks: np.ndarray,
    h_inf: np.ndarray,
    gl: np.ndarray,
    observed: np.ndarray,
    law: np.ndarray,
    sub_starts: np.ndarray,
    sub_stops: np.ndarray,
    eval_flip_mask: np.ndarray,
    site_flip_floor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass whole-block cavity relapse stats ``(cm_wb, do_wb, dm_wb, pos_flip_excess)`` on
    ``active_blocks`` without mutating ``log_em`` or allocating a third 4D tensor."""
    k = max(0, log_em.shape[2] - 1)
    dummy_cid = np.full((k, len(blk_sub_starts)), -1, dtype=np.int64)
    _l, _r, _c, out_cm, out_do, out_dm, out_pos_flip = _run_wb_rescue(
        log_em, em_full, em_unc, em_self_c2, sub_recomb, intervals_morgans, rate, background_mass,
        blk_sub_starts, blk_sub_stops, active_blocks, dummy_cid, eval_all_rows=True,
        em_c2_c2=em_c2_c2, partner_unmasked_sub=partner_unmasked_sub, sub_weights=sub_weights,
        h_inf=h_inf, gl=gl, observed=observed, law=law, sub_starts=sub_starts, sub_stops=sub_stops,
        eval_flip_mask=eval_flip_mask, site_flip_floor=site_flip_floor,
    )
    return out_cm, out_do, out_dm, out_pos_flip


_DIRTY_EM_CACHE_BYTES = 64 << 20
_MAX_RELAPSE_ROUNDS_FLOOR = 8


def _relapse_round_budget(founders: int) -> int:
    """Cap monotone relapse verification at O(log K) rounds, keeping normal 0-3 rounds untouched."""
    return max(_MAX_RELAPSE_ROUNDS_FLOOR, 2 * math.ceil(math.log2(max(2, int(founders)))))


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
    *,
    h_work: np.ndarray | None = None,
    h_work_mask: np.ndarray | None = None,
    prev_unmasked: np.ndarray | None = None,
    dirty_cache: dict[int, tuple[bytes, np.ndarray]] | None = None,
    dirty_cache_budget: list[int] | None = None,
) -> None:
    """Populate ``out`` with log emissions for ``h_inf`` masked by ``unmasked`` using zero 4D temporaries."""
    dirty_mask = np.any(unmasked, axis=0)
    if prev_unmasked is not None:
        changed_mask = np.any(unmasked != prev_unmasked, axis=0)
        clean_blocks = np.ascontiguousarray(np.flatnonzero(changed_mask & (~dirty_mask)), dtype=np.int64)
        dirty_blocks = np.ascontiguousarray(np.flatnonzero(changed_mask & dirty_mask), dtype=np.int64)
    else:
        clean_blocks = np.ascontiguousarray(np.flatnonzero(~dirty_mask), dtype=np.int64)
        dirty_blocks = np.ascontiguousarray(np.flatnonzero(dirty_mask), dtype=np.int64)
    if len(clean_blocks):
        _copy_blocks(em_full, out, clean_blocks)
    if not len(dirty_blocks):
        return
    miss_blocks: list[int] | np.ndarray = dirty_blocks
    miss_keys: list[bytes] = []
    if dirty_cache is not None:
        misses: list[int] = []
        for b in dirty_blocks:
            b_int = int(b)
            col_key = unmasked[:, b_int].tobytes()
            cached = dirty_cache.get(b_int)
            if cached is not None and cached[0] == col_key:
                out[:, b_int] = cached[1]
            else:
                misses.append(b_int)
                miss_keys.append(col_key)
        if not misses:
            return
        miss_blocks = np.ascontiguousarray(misses, dtype=np.int64)
    if h_work is not None and h_work_mask is not None:
        for b in miss_blocks:
            diff = unmasked[:, b] != h_work_mask[:, b]
            if np.any(diff):
                lo, hi = int(starts[b]), int(stops[b])
                for r in np.flatnonzero(diff):
                    if unmasked[r, b]:
                        h_work[r, lo:hi] = -1
                    else:
                        h_work[r, lo:hi] = h_inf[r, lo:hi]
                h_work_mask[diff, b] = unmasked[diff, b]
        h_buf = h_work
    else:
        h_buf = np.array(h_inf, dtype=np.int8, copy=True)
        for b in miss_blocks:
            lo, hi = int(starts[b]), int(stops[b])
            for r in np.flatnonzero(unmasked[:, b]):
                h_buf[r, lo:hi] = -1
    _emission_grid_blocks(h_buf, gl, observed, law, starts, stops, miss_blocks, out)
    if dirty_cache is not None and dirty_cache_budget is not None:
        limit = dirty_cache_budget[1]
        evictable: list[int] | None = None
        for b, col_key in zip(miss_blocks, miss_keys, strict=True):
            b_int = int(b)
            prev = dirty_cache.pop(b_int, None)
            if prev is not None:
                dirty_cache_budget[0] -= prev[1].nbytes
            sub_bytes = int(out[:, b_int].size * out.itemsize)
            if sub_bytes > limit:
                continue
            if dirty_cache_budget[0] + sub_bytes > limit:
                if evictable is None:
                    evictable = [k_b for k_b in dirty_cache if not dirty_mask[k_b]]
                while evictable and dirty_cache_budget[0] + sub_bytes > limit:
                    evicted = dirty_cache.pop(evictable.pop(), None)
                    if evicted is not None:
                        dirty_cache_budget[0] -= evicted[1].nbytes
            if dirty_cache_budget[0] + sub_bytes <= limit:
                dirty_cache[b_int] = (col_key, out[:, b_int].copy())
                dirty_cache_budget[0] += sub_bytes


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
    em_full, em_unc, em_self_c2, em_c2_c2 = _emission_grid_with_code2_pair(h_inf, gl, observed, law, sub_starts, sub_stops)
    cav = np.empty_like(em_full)

    unmasked = np.ascontiguousarray(mult >= 2, dtype=np.bool_)
    seen_masks: set[bytes] = set()
    converged_iters = 0
    delta_own = np.zeros((k, bins), dtype=np.float64)
    delta_mix = np.zeros((k, bins), dtype=np.float64)
    car_mass = np.zeros((k, bins), dtype=np.float64)
    cm_sub = np.zeros((k, n_sub), dtype=np.float64)
    slots_sub: np.ndarray | None = None
    cav_mask_key: bytes | None = None
    stats_partner_masked = False

    unmask_threshold = -float(parameters.unmask_log_odds)
    flip_threshold = float(parameters.unmask_log_odds)
    site_flip_floor = float(parameters.rescue_site_flip_floor)
    hurt_mass_ratio = float(parameters.rescue_hurt_mass_ratio)
    established_floor = float(parameters.established_carriers)
    zero_mass_cap = float(parameters.zero_carrier_mass)
    count_band = float(parameters.background_count_band)
    max_iters = zipper_iteration_budget(block_intervals, parameters)
    dup = mult >= 2
    sub_recomb = block_recombination_probability(sub_intervals, float(rate), n_sub, spans_morgans=sub_spans)
    sub_weights = np.ascontiguousarray(sub_stops - sub_starts, dtype=np.float64)

    def _expand_mask(mask: np.ndarray) -> np.ndarray:
        return mask if is_identity else np.ascontiguousarray(mask[:, sub_to_block], dtype=np.bool_)

    def _eval_stats(unm_sub: np.ndarray, *, partner_mask: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        claim_threads()
        cm_s, do_s, dm_s = _cavity_block_stats(
            cav,
            em_full,
            em_unc,
            em_self_c2,
            sub_recomb,
            em_c2_c2=em_c2_c2 if partner_mask else None,
            partner_unmasked_sub=unm_sub if partner_mask else None,
        )
        if is_identity:
            return cm_s, cm_s, do_s, dm_s
        cm_out, do_out, dm_out = _aggregate_subbin_stats(
            cm_s, do_s, dm_s, sub_starts, sub_stops, blk_sub_starts, blk_sub_stops
        )
        return cm_s, cm_out, do_out, dm_out

    cav_em_sub: np.ndarray | None = None
    h_work_state: list[tuple[np.ndarray, np.ndarray]] = []
    dirty_cache: dict[int, tuple[bytes, np.ndarray]] = {}
    dirty_cache_budget = [0, min(_DIRTY_EM_CACHE_BYTES, int(em_full.nbytes))]

    def _fill_cav(unm_sub: np.ndarray, *, cache: bool = False) -> None:
        nonlocal cav_em_sub
        claim_threads()
        if not h_work_state and np.any(unm_sub):
            h_work_state.append((h_inf.copy(), np.zeros((k, n_sub), dtype=np.bool_)))
        hw, hwm = h_work_state[0] if h_work_state else (None, None)
        use_cache = cache or bool(dirty_cache)
        _fill_masked_emissions(
            h_inf,
            unm_sub,
            em_full,
            gl,
            observed,
            law,
            sub_starts,
            sub_stops,
            cav,
            h_work=hw,
            h_work_mask=hwm,
            prev_unmasked=cav_em_sub,
            dirty_cache=dirty_cache if use_cache else None,
            dirty_cache_budget=dirty_cache_budget if cache else None,
        )
        cav_em_sub = unm_sub

    def _refresh_cavity(unm_sub: np.ndarray, *, fill: bool = True) -> np.ndarray:
        nonlocal cav_em_sub
        if fill:
            _fill_cav(unm_sub)
        claim_threads()
        cav_em_sub = None
        return _carrier_weights(cav, sub_intervals, float(rate), float(unknown_mass), count_band)

    for it in range(max_iters):
        key = unmasked.tobytes()
        if key in seen_masks:
            break
        seen_masks.add(key)
        converged_iters = it + 1

        unm_sub = _expand_mask(unmasked)
        slots_sub = _refresh_cavity(unm_sub)
        cav_mask_key = key

        # A15-03 Pass-0 rule: mask unmasked partners via em_c2_c2 ONLY for it >= 1 (once genuine unmasks
        # remain rather than the Pass-0 simultaneous mask of every duplicate owner).
        use_pm = it >= 1
        cm_sub, car_mass, delta_own, delta_mix = _eval_stats(unm_sub, partner_mask=use_pm)
        stats_partner_masked = use_pm

        established = np.any((~unmasked) & (car_mass >= established_floor), axis=1)
        cand = dup | unmasked
        cand[:, 1:] |= unmasked[:, :-1]
        cand[:, :-1] |= unmasked[:, 1:]
        hurt = (delta_own < unmask_threshold) & (delta_mix < 0.0)
        new_unmasked = cand & established[:, None] & (hurt | (dup & (car_mass < zero_mass_cap)))
        if np.array_equal(new_unmasked, unmasked):
            break
        unmasked = new_unmasked

    # Post-convergence whole-block two-sided symmetrized excess-mass rescue (V3b_STRICT_HURT_BH)
    # with exact internal Morgan propagation (A15-02), partner code=2 masking (A15-03), fused
    # site-flip opposition, strict garbage-collector guard on hurt_base cells, and monotone
    # whole-block relapse verification iterated to convergence.
    u_base = unmasked
    cand_rescue = u_base & dup
    if max_iters > 0 and np.any(cand_rescue):
        base_key = u_base.tobytes()
        u_base_sub = _expand_mask(u_base)
        if cav_mask_key != base_key:
            slots_sub = _refresh_cavity(u_base_sub)
            cav_mask_key = base_key
            stats_partner_masked = False
        if not stats_partner_masked:
            cm_sub, car_mass, delta_own, delta_mix = _eval_stats(u_base_sub, partner_mask=True)
            stats_partner_masked = True
        cm_b = car_mass
        hurt_b = (delta_own < unmask_threshold) & (delta_mix < 0.0)

        active_blocks = np.ascontiguousarray(np.any(cand_rescue, axis=0), dtype=np.bool_)
        trial = u_base & (~dup)
        class_id = _allele_class_ids(h_inf, starts, stops, active_blocks, active_rows=~trial)
        if np.any(class_id >= 0):
            trial_sub = _expand_mask(trial)
            if np.any(trial):
                # Invalidate cav_mask_key before overwriting cav with trial emissions so the final
                # sync block always restores cav/slots_sub/stats for the returned mask if nothing rescues.
                cav_mask_key = None
                _fill_cav(trial_sub)
                rescue_log_em = cav
            else:
                # Empty trial mask equals unmasked baseline emissions: read em_full directly so cav
                # and cav_mask_key remain valid and no redundant 4D copy or final rebuild is needed.
                rescue_log_em = em_full
            eval_flip_mask = np.ascontiguousarray(cand_rescue & (class_id >= 0), dtype=np.bool_)
            claim_threads()
            l_exc, r_exc, c_exc, do_wb, dm_wb, pos_flip_excess = _cavity_block_rescue(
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
                em_c2_c2=em_c2_c2,
                partner_unmasked_sub=trial_sub,
                sub_weights=sub_weights,
                h_inf=h_inf,
                gl=gl,
                observed=observed,
                law=law,
                sub_starts=sub_starts,
                sub_stops=sub_stops,
                eval_flip_mask=eval_flip_mask,
                site_flip_floor=site_flip_floor,
            )
            converged_iters += 1

            is_bh = np.zeros((k, bins), dtype=np.bool_)
            for b in np.flatnonzero(active_blocks):
                col = class_id[:, b]
                for cid_val in range(int(col.max()) + 1):
                    members = np.flatnonzero(col == cid_val)
                    if len(members) >= 2 and bool(np.all(u_base[members, b])):
                        is_bh[members, b] = True

            flank_excess = float(parameters.rescue_flank_excess)
            ok_lr = (l_exc >= flank_excess) & (r_exc >= flank_excess)
            ok_bh = is_bh & (np.maximum(l_exc, r_exc) >= established_floor)
            ok_hurt_gc = (~hurt_b) | (
                (pos_flip_excess <= 0.0) & (cm_b < hurt_mass_ratio * np.maximum(c_exc, 1e-6))
            )
            rescued = (
                cand_rescue
                & (class_id >= 0)
                & (c_exc >= established_floor)
                & (ok_lr | ok_bh)
                & (do_wb > 0.0)
                & (dm_wb > 0.0)
                & (pos_flip_excess <= flip_threshold)
                & ok_hurt_gc
            )
            if np.any(rescued):
                u_cur = u_base & (~rescued)
                for _relapse_round in range(_relapse_round_budget(k)):
                    still_res = rescued & (~u_cur)
                    if not np.any(still_res):
                        break
                    key_v = u_cur.tobytes()
                    unm_sub = _expand_mask(u_cur)
                    _fill_cav(unm_sub, cache=True)

                    # Evaluate exact whole-block cavity relapse stats + site-flip opposition directly on
                    # cav's masked log emissions BEFORE _carrier_weights overwrites cav in place (zero 3rd 4D tensor).
                    act_res = np.ascontiguousarray(np.any(still_res, axis=0), dtype=np.bool_)
                    claim_threads()
                    cm_w, do_w, dm_w, pos_flip_v = _whole_block_relapse_eval(
                        cav,
                        em_full,
                        em_unc,
                        em_self_c2,
                        em_c2_c2,
                        unm_sub,
                        sub_recomb,
                        sub_weights,
                        sub_intervals,
                        float(rate),
                        float(unknown_mass),
                        blk_sub_starts,
                        blk_sub_stops,
                        act_res,
                        h_inf,
                        gl,
                        observed,
                        law,
                        sub_starts,
                        sub_stops,
                        still_res,
                        site_flip_floor,
                    )

                    slots_sub = _refresh_cavity(unm_sub, fill=False)
                    cav_mask_key = key_v
                    converged_iters += 1
                    cm_sub, car_mass, delta_own, delta_mix = _eval_stats(unm_sub, partner_mask=True)
                    stats_partner_masked = True

                    cm_chk, do_chk, dm_chk = car_mass, delta_own, delta_mix
                    if not is_identity:
                        wide_res = act_res & ((blk_sub_stops - blk_sub_starts) > 1)
                        if np.any(wide_res):
                            cm_chk, do_chk, dm_chk = car_mass.copy(), delta_own.copy(), delta_mix.copy()
                            cm_chk[:, wide_res] = cm_w[:, wide_res]
                            do_chk[:, wide_res] = do_w[:, wide_res]
                            dm_chk[:, wide_res] = dm_w[:, wide_res]

                    est_v = np.any((~u_cur) & (cm_chk >= established_floor), axis=1)
                    hurt_v = (do_chk < unmask_threshold) & (dm_chk < 0.0)
                    relapse = still_res & est_v[:, None] & (hurt_v | (cm_chk < zero_mass_cap) | (pos_flip_v > flip_threshold))
                    if not np.any(relapse):
                        break
                    u_cur = u_cur | relapse
                unmasked = u_cur

    # Recompute final cavity stats whenever the loop exited before evaluating the returned mask
    # (cycle break, max_iterations, relapse emptying rescued, or rescue trial overwriting cav),
    # keeping delta_own/car_mass consistent regardless of return_cavity.
    final_key = unmasked.tobytes()
    need_cav = cav_mask_key != final_key
    if need_cav or ((not stats_partner_masked) and np.any(unmasked)):
        unm_sub = _expand_mask(unmasked)
        if need_cav:
            slots_sub = _refresh_cavity(unm_sub)
        cm_sub, car_mass, delta_own, _delta_mix = _eval_stats(unm_sub, partner_mask=True)
    dirty_cache.clear()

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


def _carrier_marginals(cav_sub: np.ndarray, k: int) -> np.ndarray:
    """float64[N, M_sub, K]: per-sample, per-sub-bin marginal carrier probability (homozygote counted once)."""
    return (
        cav_sub[:, :, :k, :].sum(axis=3)
        + cav_sub[:, :, :, :k].sum(axis=2)
        - np.diagonal(cav_sub, axis1=2, axis2=3)[:, :, :k]
    )


def _dominant_single_carrier(
    w_s: np.ndarray,
    cav_sub: np.ndarray,
    u: int,
    r: int,
    k: int,
    unmasked_blk: np.ndarray,
    min_m: float,
    max_m: float,
    top_w: float,
) -> tuple[int, tuple[int, ...]]:
    """Return ``(s_top, tied_partners)`` when founder ``r`` has a unique dominant carrier with known partner(s)."""
    w_top = float(np.max(w_s))
    tot_m = float(w_s.sum())
    if tot_m < min_m or tot_m > max_m or w_top < top_w:
        return -1, ()
    top_samples = np.flatnonzero(w_s == w_top)
    if len(top_samples) != 1:
        return -1, ()
    s_top = int(top_samples[0])
    w_rj_s = cav_sub[s_top, u, r, :] + cav_sub[s_top, u, :, r]
    w_rj_s[r] = cav_sub[s_top, u, r, r]
    # Score every partner tied for maximum flanking cavity weight (conservative minimum LLR preserves
    # row-permutation invariance and 0/1 swap equivariance); unknown or unmasked partners cannot pass.
    tied = np.flatnonzero(w_rj_s == float(np.max(w_rj_s)))
    if len(tied) == 0:
        return -1, ()
    partners = tuple(int(p_raw) for p_raw in tied)
    if any(p >= k or (p != r and bool(unmasked_blk[p])) for p in partners):
        return -1, ()
    return s_top, partners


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

    w_r = _carrier_marginals(cav_sub, k)

    for r in active_rows:
        is_intact = bool(intact_mask[r])
        dom_sample = [-1] * m_sub
        dom_partners: list[tuple[int, ...]] = [()] * m_sub
        for u in range(m_sub):
            s_top, partners = _dominant_single_carrier(w_r[:, u, r], cav_sub, u, int(r), k, unmasked_blk, min_m, max_m, top_w)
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


def _eligible_single_carrier_subbins(
    cav_sub: np.ndarray,
    unmasked_blk: np.ndarray,
    k: int,
    parameters: GapRefitParameters,
) -> np.ndarray:
    """bool[M_sub]: exact single-carrier eligibility per sub-bin (A15-09 pre-filter).

    Mirrors the carrier-dominance and known-partner predicates of :func:`single_carrier_block_calls`
    so ``gap_refit_component`` skips ``_refit_block_sites`` on unmasked blocks and sub-bins where no
    unmasked row can pass single-carrier recovery (zero change to calls, nondrop_passed, nondrop_llr,
    or called_counts; preserves 3-way symmetry because skipped entries keep posterior_alt == 0.5).
    """
    m_sub = int(cav_sub.shape[1])
    eligible = np.zeros(m_sub, dtype=np.bool_)
    if m_sub == 0 or cav_sub.shape[0] == 0:
        return eligible
    active_rows = np.flatnonzero(unmasked_blk)
    if len(active_rows) == 0:
        return eligible
    min_m = float(parameters.single_carrier_min_mass)
    max_m = float(parameters.single_carrier_max_mass)
    top_w = float(parameters.single_carrier_top_weight)
    w_r = _carrier_marginals(cav_sub, k)
    for u in range(m_sub):
        for r in active_rows:
            if _dominant_single_carrier(w_r[:, u, r], cav_sub, u, int(r), k, unmasked_blk, min_m, max_m, top_w)[0] >= 0:
                eligible[u] = True
                break
    return eligible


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
            unm_blk = unmask.unmasked[:, b]
            if sb_layout is None:
                s0, s1 = int(b), int(b) + 1
            else:
                s0, s1 = int(sb_layout.block_sub_starts[b]), int(sb_layout.block_sub_stops[b])
            eligible_sb = _eligible_single_carrier_subbins(unmask.cavity[:, s0:s1], unm_blk, k, parameters)
            if not np.any(eligible_sb):
                # A15-09: no unmasked row in block b is single-carrier eligible; wipe chimeric calls to -1
                # without wasting site_release_marginals on 0-carrier or multi-carrier unmasked blocks.
                calls[unm_blk, lo:hi] = -1
                continue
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
                for idx_sb, sb in enumerate(range(s0, s1)):
                    sb_lo, sb_hi = int(sb_layout.starts[sb]), int(sb_layout.stops[sb])
                    if not bool(eligible_sb[idx_sb]):
                        sb_len = sb_hi - sb_lo
                        q_parts.append(np.full((k, sb_len), 0.5, dtype=np.float64))
                        shell_parts.append(np.zeros((k, sb_len), dtype=np.float64))
                        multi_parts.append(np.zeros(sb_len, dtype=np.bool_))
                        continue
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
