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
     ``pos_flip_excess`` re-check) up to ``_relapse_round_budget(K)`` rounds, failing closed row-wise
     to ``u_base`` (with ``relapse_budget_exhausted=True``) for any still-relapsing row(s) and
     re-verifying remaining rescued rows (at most ``K`` row-level cleanup passes) if the budget is
     exhausted.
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

import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numba import get_num_threads, prange

from ....core.kernels import kernel, ro_view
from ...shared.alleles import complement_calls
from ...shared.misfit import cohort_law
from ..parameters import GAP_REFIT_RESCUE_HURT_MASS_RATIO, GAP_REFIT_RESCUE_SITE_FLIP_FLOOR, GapRefitParameters
from . import cavity as _cavity
from .cavity import (
    _RESCUE_REDUCTION_BYTES,
    _ZERO_RUN_SLAB_BYTES,
    CavitySubbins,
    _build_active_block_classes,
    _carrier_weights,
    _cavity_block_stats_bins,
    _cavity_span_lanes,
    _ceil_snap,
    _copy_blocks,
    _emission_grid,
    _emission_grid_blocks,
    _emission_grid_with_code2_pair,
    _inc_cavity_init_kernel,
    _inc_cavity_update_kernel,
    _prepare_hmm_params,
    _wb_relapse_from_cached_lanes,
    _wb_rescue_engine_lanes,
    block_recombination_probability,
    build_cavity_subbins,
)
from .cavity import (
    _cavity_block_stats as _cavity_block_stats_base,
)
from .parameters import TINY_LIKELIHOOD, SitePosteriorParameters
from .site_posterior import INFO_FIELDS, INFO_MULTIMODAL, guard_withholds, site_release_marginals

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
    "cavity_workspace_bytes",
    "non_dropout_llr",
    "dominant_single_carrier_subbin",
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
    relapse_budget_exhausted: bool = False
    expected_bg_copies: np.ndarray | None = None
    unmask_score: np.ndarray | None = None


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
    relapse_budget_exhausted: bool = False

    @property
    def recovered(self) -> np.ndarray:
        """bool[K, B]: unmasked (founder, block) cells that passed non-dropout and released at least one call."""
        return self.unmasked & self.nondrop_passed & (self.called_counts > 0)


# Smooth transition scales for D05-03 / D05-10 / D05-11 / D05-13 (strictly 3-way symmetric).
_SOFTMIN_TAU = 0.25
_NONDROP_SHRINK_SCALE = 1.0  # nats above nondrop_min_llr over which single-carrier posterior ramps smoothly from 0.5 to q


def _smoothstep_arr(x: np.ndarray) -> np.ndarray:
    """C^1 cubic smoothstep clipped to [0, 1]."""
    u = np.clip(x, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _smoothstep_scalar(x: float) -> float:
    """Scalar C^1 cubic smoothstep clipped to [0, 1]."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x * x * (3.0 - 2.0 * x)


def _softmin2(a: np.ndarray, b: np.ndarray, tau: float = _SOFTMIN_TAU) -> np.ndarray:
    """Conservative C^infty smooth minimum ``<= min(a, b)``, overflow-safe."""
    m = np.minimum(a, b)
    return m - tau * np.log(np.exp((m - a) / tau) + np.exp((m - b) / tau))


def _established_weight(car_mass: np.ndarray, unmasked: np.ndarray, established_floor: float) -> np.ndarray:
    """float64[K]: empirical-Bayes carrier-support weight in [0, 1] replacing binary ``>= 1.8`` switch (D05-03).

    Exact 0.0 for single-carrier foreign rows (``max_kept <= 0.70 * floor``, ~1.26 at floor=1.8),
    exact 1.0 for clear multi-carrier flanks (``max_kept >= 1.05 * floor``, ~1.89 at floor=1.8),
    and C^1 cubic smoothstep in between so crossing ``established_floor`` scales unmasking evidence
    progressively per block rather than flipping an entire founder row at once.
    """
    if established_floor <= 0.0:
        return np.ones(car_mass.shape[0], dtype=np.float64)
    kept_cm = np.where(~unmasked, car_mass, 0.0)
    max_kept = np.max(kept_cm, axis=1) if kept_cm.shape[1] > 0 else np.zeros(car_mass.shape[0], dtype=np.float64)
    lo = 0.70 * established_floor
    hi = 1.05 * established_floor
    return _smoothstep_arr((max_kept - lo) / max(hi - lo, 1e-12))


def _unmask_cell_scores(
    delta_own: np.ndarray,
    delta_mix: np.ndarray,
    car_mass: np.ndarray,
    dup: np.ndarray,
    unmasked: np.ndarray,
    unmask_log_odds: float,
    zero_mass_cap: float,
    established_floor: float,
) -> np.ndarray:
    """float64[K, B]: continuous unmasking evidence score combining establishment support, hurt, and zero-carrier mass (D05-03, D05-10)."""
    est_w = _established_weight(car_mass, unmasked, established_floor)
    own_scale = max(0.25 * unmask_log_odds, 0.5)
    s_own = (-delta_own - unmask_log_odds) / own_scale
    s_mix = (-delta_mix) / 1.0
    hurt_score = _softmin2(s_own, s_mix, tau=_SOFTMIN_TAU)
    zero_scale = max(0.25 * zero_mass_cap, 0.05)
    zero_score = (zero_mass_cap - car_mass) / zero_scale
    cell_ev = np.where(dup, np.maximum(hurt_score, zero_score), hurt_score)
    # Continuous empirical-Bayes gating: est_w=0 gives -2.0 (foreign rows never unmask); est_w=1 gives cell_ev.
    return est_w[:, None] * cell_ev - (1.0 - est_w[:, None]) * 2.0


def _rescue_log_odds_score(
    c_exc: np.ndarray,
    l_exc: np.ndarray,
    r_exc: np.ndarray,
    is_bh: np.ndarray,
    do_wb: np.ndarray,
    dm_wb: np.ndarray,
    pos_flip_excess: np.ndarray,
    cm_b: np.ndarray,
    delta_own_b: np.ndarray,
    delta_mix_b: np.ndarray,
    established_floor: float,
    flank_excess: float,
    unmask_log_odds: float,
    hurt_mass_ratio: float,
) -> np.ndarray:
    """float64[K, B]: smooth combined log-odds rescue score replacing brittle 7-predicate ``pos_flip <= 0`` veto (D05-11)."""
    tau = _SOFTMIN_TAU
    flip_thr = float(unmask_log_odds)
    # Continuous hurt severity in [0, 1] from base-mask (delta_own, delta_mix).
    hurt_sev = _smoothstep_arr((-delta_own_b - (flip_thr - 1.0)) / 2.0) * _smoothstep_arr((-delta_mix_b + 0.5) / 1.5)
    # Smooth hurt-adjusted site-flip allowance: flip_thr (~6.91) when not hurt -> ~0.15*flip_thr (~1.04) when strongly hurt
    # (never collapses to a brittle 0.0 zero-tolerance veto against 1 noisy site!).
    eff_flip_cap = np.maximum(flip_thr * (1.0 - 0.85 * hurt_sev), 0.5)

    s_center = (c_exc - established_floor) / 0.5
    lr_margin = _softmin2(l_exc - flank_excess, r_exc - flank_excess, tau=tau)
    bh_margin = np.maximum(l_exc, r_exc) - established_floor
    f_margin = np.where(is_bh, np.maximum(lr_margin, bh_margin), lr_margin)
    s_flank = f_margin / 0.5
    s_ev = _softmin2(do_wb, dm_wb, tau=tau)
    s_flip = (eff_flip_cap - pos_flip_excess) / np.maximum(0.5 * eff_flip_cap, 0.5)
    gc_cap = hurt_mass_ratio * np.maximum(c_exc, 1e-6)
    s_gc = (gc_cap - cm_b) / np.maximum(0.25 * gc_cap, 0.1)

    # Overflow-safe normalized softmin across the 4 base predicates + hurt_sev-weighted garbage-collector term.
    neg_terms = (-s_center / tau, -s_flank / tau, -s_ev / tau, -s_flip / tau)
    m = np.maximum(np.maximum(neg_terms[0], neg_terms[1]), np.maximum(neg_terms[2], neg_terms[3]))
    gc_arg = -s_gc / tau
    m = np.where(hurt_sev > 0.0, np.maximum(m, gc_arg), m)
    gc_diff = np.where(hurt_sev > 0.0, gc_arg - m, 0.0)
    acc = (
        np.exp(neg_terms[0] - m)
        + np.exp(neg_terms[1] - m)
        + np.exp(neg_terms[2] - m)
        + np.exp(neg_terms[3] - m)
        + np.where(hurt_sev > 0.0, hurt_sev * np.exp(gc_diff), 0.0)
    )
    denom = 4.0 + hurt_sev
    return -tau * (m + np.log(np.maximum(acc / denom, 1e-300)))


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


@kernel(
    overloads="i64, i64, f64[3], b[2], f64[3], f64[3], f64[1], f64[2], f64[2], b[1]",
    cache=True, nogil=True,
)
def _refit_block_site_one(off, start, gl, observed, cavity_b, cohort, settings, q_blk, shell_blk, multi_blk):
    """Evaluate exact/core ``site_release_marginals`` for one site offset ``off`` (outlined from ``prange``)."""
    site = start + off
    q, _cnt, _mass, shell, info, _bnd, _ins = site_release_marginals(
        gl[:, site], observed[:, site], cavity_b, cohort[:, site], settings
    )
    q_blk[:, off] = q
    shell_blk[:, off] = shell
    multi_blk[off] = info[INFO_MULTIMODAL] != 0


@kernel(overloads="f64[3], b[2], f64[3], f64[3], i64, i64, f64[1]", cache=True, parallel=True, nogil=True)
def _refit_block_sites(gl, observed, cavity_b, cohort, start, stop, settings):
    """Evaluate exact/core site_release_marginals across sites [start, stop) of one block in parallel."""
    k = cavity_b.shape[1] - 1
    length = stop - start
    q_blk = np.full((k, length), 0.5)
    shell_blk = np.zeros((k, length))
    multi_blk = np.zeros(length, dtype=np.bool_)
    for off in prange(length):
        _refit_block_site_one(np.int64(off), start, gl, observed, cavity_b, cohort, settings, q_blk, shell_blk, multi_blk)
    return q_blk, shell_blk, multi_blk


def _require_cw(arr: np.ndarray, dtype) -> np.ndarray:
    """Return a C-contiguous, writeable array of ``dtype`` (zero-copy when already C+W)."""
    return np.require(arr, dtype=dtype, requirements=("C", "W"))


def _bind_claim(claim_threads: Callable[..., object]) -> Callable[[int | None], object]:
    """Adapt a 0-arg or work-capped ``claim_threads`` callback so each kernel passes its parallel width."""
    try:
        params = list(inspect.signature(claim_threads).parameters.values())
    except (TypeError, ValueError):
        return lambda _work=None: claim_threads()
    accepts_pos = any(
        p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        )
        for p in params
    )
    if accepts_pos:
        return lambda work=None: claim_threads(None if work is None else max(1, int(work)))
    accepts_kw = any(
        (
            p.name == "max_threads"
            and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        )
        or p.kind == inspect.Parameter.VAR_KEYWORD
        for p in params
    )
    if accepts_kw:
        return lambda work=None: claim_threads(max_threads=None if work is None else max(1, int(work)))
    return lambda _work=None: claim_threads()


def _accumulate_pass1_chunk(
    cav_c: np.ndarray,
    s0: int,
    s1: int,
    k: int,
    active_subs_list: list[int],
    sub_owner: list[int],
    unm_rows_by_blk: dict[int, np.ndarray],
    active_cav: np.ndarray | None,
    tot_m: np.ndarray,
    w_top: np.ndarray,
    w_second: np.ndarray,
    top_cnt: np.ndarray,
    top_s: np.ndarray,
    top_row: np.ndarray,
) -> None:
    """Accumulate Pass-1 single-carrier dominance stats (and optional ``active_cav`` slices) from one sample chunk."""
    for u_idx, sb in enumerate(active_subs_list):
        cv = cav_c[:, sb]
        if active_cav is not None:
            active_cav[s0:s1, u_idx] = cv
        w_u = cv[:, :k, :].sum(axis=2) + cv[:, :, :k].sum(axis=1) - np.diagonal(cv, axis1=1, axis2=2)[:, :k]
        for r in unm_rows_by_blk[sub_owner[u_idx]]:
            r_int = int(r)
            w_col = w_u[:, r_int]
            tot_m[u_idx, r_int] += float(w_col.sum())
            n_col = len(w_col)
            if n_col == 0:
                continue
            lmax = float(np.max(w_col))
            if n_col >= 2:
                # Top-2 values within this chunk to track global second-highest carrier weight smoothly (D05-13b).
                part = np.partition(w_col, n_col - 2)
                lsec = float(part[n_col - 2])
            else:
                lsec = -np.inf
            prev = float(w_top[u_idx, r_int])
            prev2 = float(w_second[u_idx, r_int])
            if lmax > prev:
                hits = np.flatnonzero(w_col == lmax)
                w_second[u_idx, r_int] = max(prev, lsec)
                w_top[u_idx, r_int] = lmax
                top_cnt[u_idx, r_int] = len(hits)
                if len(hits) == 1:
                    sl = int(hits[0])
                    top_s[u_idx, r_int] = s0 + sl
                    row = cv[sl, r_int, :] + cv[sl, :, r_int]
                    row[r_int] = cv[sl, r_int, r_int]
                    top_row[u_idx, r_int] = row
                else:
                    top_s[u_idx, r_int] = -1
            elif lmax == prev:
                w_second[u_idx, r_int] = prev
                top_cnt[u_idx, r_int] += int(np.count_nonzero(w_col == lmax))
                top_s[u_idx, r_int] = -1
            elif lmax > prev2:
                w_second[u_idx, r_int] = lmax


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


_default_cavity_block_stats = _cavity_block_stats
_default_carrier_weights = _carrier_weights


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
    ext_flip_acc: np.ndarray | None = None,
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
    if ext_flip_acc is None:
        return _wb_rescue_engine_lanes(
            log_em, em_full, em_unc, em_self_c2, c2_arr, pm_arr, bool(apply_pm),
            _require_cw(sub_recomb, np.float64), w_arr, _require_cw(intervals_morgans, np.float64),
            float(rate), float(background_mass), _require_cw(blk_sub_starts, np.int64),
            _require_cw(blk_sub_stops, np.int64), _require_cw(active_blocks, np.bool_),
            _require_cw(class_id, np.int64), bool(eval_all_rows), False,
            h_arr, gl_arr, obs_arr, law_arr, ss_arr, se_arr, fm_arr, float(site_flip_floor), lanes,
        )
    return _wb_rescue_engine_lanes(
        log_em, em_full, em_unc, em_self_c2, c2_arr, pm_arr, bool(apply_pm),
        _require_cw(sub_recomb, np.float64), w_arr, _require_cw(intervals_morgans, np.float64),
        float(rate), float(background_mass), _require_cw(blk_sub_starts, np.int64),
        _require_cw(blk_sub_stops, np.int64), _require_cw(active_blocks, np.bool_),
        _require_cw(class_id, np.int64), bool(eval_all_rows), False,
        h_arr, gl_arr, obs_arr, law_arr, ss_arr, se_arr, fm_arr, float(site_flip_floor), lanes,
        _require_cw(ext_flip_acc, np.float64),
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
    *,
    cached_inc: tuple[object, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass whole-block cavity relapse stats ``(cm_wb, do_wb, dm_wb, pos_flip_excess)`` on
    ``active_blocks`` without mutating ``log_em`` or allocating a third 4D tensor.

    When ``cached_inc`` supplies the already-refreshed ``(fwd_pred, bwd_msg, cav_cur, is_log, flip_cache, dirty_sub)``
    from the incremental cavity engine, evaluates active blocks directly from cached boundaries (zero full-chain HMM)
    and reuses unchanged blocks' site-flip opposition across relapse rounds (F076).
    """
    k = max(0, log_em.shape[2] - 1)
    n_blk = len(blk_sub_starts)
    if cached_inc is not None:
        fwd_pred, bwd_msg, cav_cur, is_log, flip_cache, dirty_sub = cached_inc
        lanes = min(int(cav_cur.shape[0]), max(1, int(get_num_threads())))
        prev_unm = flip_cache.get("unm_sub")
        prev_still = flip_cache.get("still")
        prev_active = flip_cache.get("active")
        prev_floor = flip_cache.get("site_flip_floor")
        prev_cm = flip_cache.get("cm")
        prev_do = flip_cache.get("do")
        prev_dm = flip_cache.get("dm")
        prev_pf = flip_cache.get("pf")
        recomp_blocks = active_blocks.copy()
        reuse_blocks = np.zeros(n_blk, dtype=np.bool_)
        if (
            prev_unm is not None
            and prev_still is not None
            and prev_active is not None
            and prev_floor == float(site_flip_floor)
            and prev_pf is not None
        ):
            for b in np.flatnonzero(active_blocks):
                b_i = int(b)
                s0, s1 = int(blk_sub_starts[b_i]), int(blk_sub_stops[b_i])
                if (
                    bool(prev_active[b_i])
                    and not bool(np.any(dirty_sub[s0:s1]))
                    and np.array_equal(partner_unmasked_sub[:, s0:s1], prev_unm[:, s0:s1])
                    and not bool(np.any(eval_flip_mask[:, b_i] & ~prev_still[:, b_i]))
                ):
                    recomp_blocks[b_i] = False
                    reuse_blocks[b_i] = True
        if np.any(recomp_blocks):
            eval_sub_mask = np.ascontiguousarray(eval_flip_mask & recomp_blocks[None, :], dtype=np.bool_)
            out_cm, out_do, out_dm, out_pf = _wb_relapse_from_cached_lanes(
                fwd_pred, bwd_msg, cav_cur, em_full, is_log, em_unc, em_self_c2, em_c2_c2,
                _require_cw(partner_unmasked_sub, np.bool_),
                _require_cw(sub_recomb, np.float64), _require_cw(sub_weights, np.float64),
                _require_cw(intervals_morgans, np.float64), float(rate), float(background_mass),
                _require_cw(blk_sub_starts, np.int64), _require_cw(blk_sub_stops, np.int64),
                _require_cw(recomp_blocks, np.bool_), _require_cw(h_inf, np.int8),
                _require_cw(gl, np.float64), _require_cw(observed, np.bool_), _require_cw(law, np.float64),
                _require_cw(sub_starts, np.int64), _require_cw(sub_stops, np.int64),
                eval_sub_mask, float(site_flip_floor), lanes,
            )
        else:
            out_cm = np.zeros((k, n_blk), dtype=np.float64)
            out_do = np.zeros((k, n_blk), dtype=np.float64)
            out_dm = np.zeros((k, n_blk), dtype=np.float64)
            out_pf = np.zeros((k, n_blk), dtype=np.float64)
        if np.any(reuse_blocks):
            out_cm[:, reuse_blocks] = prev_cm[:, reuse_blocks]
            out_do[:, reuse_blocks] = prev_do[:, reuse_blocks]
            out_dm[:, reuse_blocks] = prev_dm[:, reuse_blocks]
            out_pf[:, reuse_blocks] = np.where(eval_flip_mask[:, reuse_blocks], prev_pf[:, reuse_blocks], 0.0)
        flip_cache["unm_sub"] = partner_unmasked_sub.copy()
        flip_cache["still"] = eval_flip_mask.copy()
        flip_cache["active"] = active_blocks.copy()
        flip_cache["site_flip_floor"] = float(site_flip_floor)
        flip_cache["cm"] = out_cm
        flip_cache["do"] = out_do
        flip_cache["dm"] = out_dm
        flip_cache["pf"] = out_pf
        return out_cm, out_do, out_dm, out_pf
    dummy_cid = np.full((k, n_blk), -1, dtype=np.int64)
    _l, _r, _c, out_cm, out_do, out_dm, out_pos_flip = _run_wb_rescue(
        log_em, em_full, em_unc, em_self_c2, sub_recomb, intervals_morgans, rate, background_mass,
        blk_sub_starts, blk_sub_stops, active_blocks, dummy_cid, eval_all_rows=True,
        em_c2_c2=em_c2_c2, partner_unmasked_sub=partner_unmasked_sub, sub_weights=sub_weights,
        h_inf=h_inf, gl=gl, observed=observed, law=law, sub_starts=sub_starts, sub_stops=sub_stops,
        eval_flip_mask=eval_flip_mask, site_flip_floor=site_flip_floor,
    )
    return out_cm, out_do, out_dm, out_pos_flip


def _accepts_kwarg(fn: object, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    p = params.get(name)
    if p is not None and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
        return True
    return any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values())


_INC_CAVITY_CACHE_BYTES = 256 << 20


_DIRTY_EM_CACHE_BYTES = 64 << 20
# Target scratch budget for concurrent 4D emission + cavity (+ code=2) grids during sample-chunked cavity passes.
# Bounds em_full + cav + code2 to <= 256 MiB (floor of 1 sample = 8 * B_sub * (2*S^2 + S + 2) bytes).
_CAVITY_GRID_BUDGET_BYTES = 256 << 20
# Covers spatial relapse waves across wide 0 cM coldspots (e.g. 19 rounds on h_var_map/c3) while
# staying O(1) in chromosome length L (zero extra cost when relapse converges early in 0-3 rounds).
_MAX_RELAPSE_ROUNDS_FLOOR = 64


def _cavity_sample_chunk_size(
    n: int, n_sub: int, states: int, budget_bytes: int, *, include_em_full: bool = True
) -> int:
    """Choose sample chunk size bounding 4D emission/cavity (+ code=2) scratch to ``budget_bytes`` (min 1)."""
    if n <= 1 or n_sub <= 0 or states <= 0:
        return max(1, int(n))
    s_int = int(states)
    per_bin_words = (2 * s_int * s_int + s_int + 2) if include_em_full else (s_int * s_int)
    per_sample = 8 * int(n_sub) * per_bin_words
    return max(1, min(int(n), int(budget_bytes) // per_sample))


def cavity_workspace_bytes(
    samples: int, sites: int, blocks: int, founders: int, threads: int = 1, *, zero_distances: bool = True
) -> int:
    """Planned peak additional bytes of one cavity refit of a component: N samples, ``sites`` sites, ``blocks``
    cavity bins B (sub-bins), K founders (S = K + 1 states), on ``threads`` threads. It is the selection refit
    task's admission figure, so it follows the route the refit takes and charges what that route holds at once:

    - site-linear arrays: the component's genotype-likelihood (3 doubles), cohort-law (2 doubles) and observed-mask
      slices per sample and site, the two per-founder posterior and support arrays, the released calls, shells
      for a block and a sub-bin, each site's posterior report, boundary, withheld count and two tie bands,
      plus background slot counts per sub-bin and block;
    - the 4-D arrays, by the same chunk rule as the code (``_cavity_sample_chunk_size`` at
      ``_CAVITY_GRID_BUDGET_BYTES``, 256 MiB). Whole grids while emissions, cavity and the code-2 terms of all
      samples fit: two (N, B, S, S) arrays, (S + 2) doubles per sample and bin, and the dirty-block cache
      (``_DIRTY_EM_CACHE_BYTES`` at most). One whole cavity array plus one sample chunk of emission, cavity and
      code-2 terms while the cavity array alone still fits. Otherwise the largest of one such sample chunk, one
      cavity-only sample chunk and the streamed pass (the budget, or five (N, S, S) slices when those are larger).
      A chunk never holds less than one sample, so beyond 256 MiB per sample this term grows with B (it is linear in
      chromosome length, never in N x B);
    - the kernels' lane buffers: two (B, S, S) arrays (predicted message and emissions) per active lane, lanes being
      the smaller of the samples processed at once and the threads; the merged log emissions of a slab of samples
      when the chain has zero-distance runs (``cavity._ZERO_RUN_SLAB_BYTES`` or one sample per lane, at most the
      samples processed at once). Unmerged retries use that same budget. The rescue pass instead uses reduction
      buffers (8 MiB with a floor of one sample). Reserve the larger of the two temporary payloads;
    - the site posterior's per-thread work, about K^2 + 8 K + 16 doubles per sample (quadratic terms, positive
      terms, messages and fields).

    With a strictly positive map (``zero_distances=False``) the merged slab cannot be used.
    Not charged: the streamed pass's backward checkpoints, ((groups - 1), N, S, S), which a task writes to the run's
    scratch and releases page by page; a direct call without scratch keeps them in memory.
    """
    n = max(0, int(samples))
    bins = max(0, int(blocks))
    k = max(0, int(founders))
    n_sites = max(0, int(sites))
    s = k + 1
    lanes_max = max(1, int(threads))
    cell = 8 * bins * s * s  # one sample's (B, S, S) slice
    code2 = 8 * bins * (s + 2)  # one sample's code-2 terms
    whole = _cavity_sample_chunk_size(n, bins, s, _CAVITY_GRID_BUDGET_BYTES, include_em_full=True)
    cavity_only = _cavity_sample_chunk_size(n, bins, s, _CAVITY_GRID_BUDGET_BYTES, include_em_full=False)
    # A whole-grid plan already has a spare grid for reductions once the unmasker returns.
    # Streaming instead reduces one cavity-only chunk to carrier probabilities. The row sum,
    # column sum and their sum can coexist (_carrier_marginals). Budget that payload separately
    # because freed HMM scratch can still be resident when the shape of the chunks changes.
    carrier_reductions = 0
    if whole >= n:
        grids = n * (2 * cell + code2) + min(_DIRTY_EM_CACHE_BYTES, n * cell)
        at_once = n
    elif cavity_only >= n:
        grids = n * cell + whole * (2 * cell + code2)
        at_once = n
    else:
        streamed = max(_CAVITY_GRID_BUDGET_BYTES, 5 * 8 * n * s * s)
        grids = max(whole * (2 * cell + code2), cavity_only * cell, streamed)
        at_once = cavity_only
        carrier_reductions = 3 * 8 * cavity_only * bins * k
    lanes = min(at_once, lanes_max)
    merged = min(at_once * cell, max(cell * lanes, _ZERO_RUN_SLAB_BYTES)) if zero_distances else 0
    # Rescue's six bin statistics and one site-flip sum per founder need at most one cell per
    # sample, founder and site for flips. Even the smallest chunk can require more than 8 MiB.
    per_sample = 8 * k * (6 * bins + n_sites)
    rescue = 0 if bins == 0 else min(n * per_sample, max(per_sample, _RESCUE_REDUCTION_BYTES))
    kernels = 2 * cell * lanes + max(merged, rescue)
    slices = n * n_sites * (3 * 8 + 2 * 8 + 1)
    site_work = lanes_max * 8 * n * (k * k + 8 * k + 16)
    # The widest block and sub-bin are each bounded by the component's site count.
    outputs = ((4 * 8 + 1) * k + 8 * (INFO_FIELDS + 4)) * n_sites
    slots = 18 * n * bins  # int8 MAP + float64 posterior mean, sub-bins and at most as many blocks
    return slices + grids + kernels + carrier_reductions + site_work + outputs + slots


def _wb_flip_layout(
    active_blocks: np.ndarray,
    blk_sub_starts: np.ndarray,
    blk_sub_stops: np.ndarray,
    class_id: np.ndarray,
    sub_starts: np.ndarray,
    sub_stops: np.ndarray,
    eval_flip_mask: np.ndarray,
    n_sub: int,
    k: int,
    eval_all_rows: bool,
) -> tuple[int, int, list[tuple[int, int, int, int]]]:
    """Compute ``(n_active, n_flip_sites_total, [(r, b, off0, blk_len), ...])`` matching ``_wb_rescue_engine_lanes``."""
    if k < 1 or ((not eval_all_rows) and k < 2) or n_sub == 0 or len(blk_sub_starts) < 2:
        return 0, 0, []
    active_idx, *_rest, n_active, _max_span = _build_active_block_classes(
        _require_cw(active_blocks, np.bool_),
        _require_cw(blk_sub_starts, np.int64),
        _require_cw(blk_sub_stops, np.int64),
        _require_cw(class_id, np.int64),
        int(n_sub),
        int(k),
        bool(eval_all_rows),
    )
    n_act = int(n_active)
    if n_act == 0:
        return 0, 0, []
    entries: list[tuple[int, int, int, int]] = []
    total = 0
    for a_idx in range(n_act):
        b = int(active_idx[a_idx])
        blk_len = int(sub_stops[int(blk_sub_stops[b]) - 1]) - int(sub_starts[int(blk_sub_starts[b])])
        if blk_len <= 0:
            continue
        for r in range(k):
            if bool(eval_flip_mask[r, b]):
                entries.append((r, b, total, blk_len))
                total += blk_len
    return n_act, total, entries


def _finalize_wb_flip(
    flip_acc: np.ndarray,
    entries: list[tuple[int, int, int, int]],
    site_flip_floor: float,
    out_pos_flip: np.ndarray,
) -> None:
    """Apply the C^1 smooth Huber hinge around ``site_flip_floor`` (matching ``cavity._wb_rescue_engine_kernel``, D05-11)."""
    floor = float(site_flip_floor)
    hw = 0.25 if floor >= 1.0 else (0.25 * floor if floor > 0.0 else 0.0)
    lo_f = floor - hw
    hi_f = floor + hw
    inv_4hw = (0.25 / hw) if hw > 0.0 else 0.0
    for r, b, off0, blk_len in entries:
        seg = flip_acc[off0 : off0 + blk_len]
        if hw > 0.0:
            hi_m = seg >= hi_f
            mid_m = (seg > lo_f) & (~hi_m)
            val = 0.0
            if np.any(hi_m):
                val += float(np.sum(seg[hi_m] - floor))
            if np.any(mid_m):
                d = seg[mid_m] - lo_f
                val += float(np.sum(d * d * inv_4hw))
            if val > 0.0:
                out_pos_flip[r, b] = val
        else:
            mask = seg > floor
            if np.any(mask):
                out_pos_flip[r, b] = float(np.sum(seg[mask] - floor))


def _sync_h_work(
    h_inf: np.ndarray,
    unm_sub: np.ndarray,
    sub_starts: np.ndarray,
    sub_stops: np.ndarray,
    h_work_state: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Return a contiguous masked panel matching ``unm_sub``, updating ``h_work_state`` in place."""
    if not np.any(unm_sub):
        return h_inf
    k, n_sub = unm_sub.shape
    if not h_work_state:
        h_work_state.append((h_inf.copy(), np.zeros((k, n_sub), dtype=np.bool_)))
    hw, hwm = h_work_state[0]
    for b in np.flatnonzero(np.any(unm_sub != hwm, axis=0)):
        b_int = int(b)
        diff = unm_sub[:, b_int] != hwm[:, b_int]
        lo, hi = int(sub_starts[b_int]), int(sub_stops[b_int])
        for r in np.flatnonzero(diff):
            hw[r, lo:hi] = -1 if unm_sub[r, b_int] else h_inf[r, lo:hi]
        hwm[diff, b_int] = unm_sub[diff, b_int]
    return hw


# For the first cleanup round, spare tails more than five cM from the
# relapsing cells only if they have one unit of slack on the normalized
# relapse score and no upward drift beyond 1e-6. Recheck every survivor
# against the final mask, independent of this rollback heuristic (D05-12).
_RELAPSE_DECOUPLE_MORGANS = 0.05
_RELAPSE_STABLE_MARGIN = -1.0
_RELAPSE_DRIFT_TOL = 1e-6


def _relapse_round_budget(founders: int) -> int:
    """Cap monotone relapse verification at O(log K) rounds (cell/run-scoped rollback to ``u_base`` if exhausted; D05-12)."""
    return max(_MAX_RELAPSE_ROUNDS_FLOOR, 2 * math.ceil(math.log2(max(2, int(founders)))))


def _active_relapse_zone(
    rescued: np.ndarray,
    still_res: np.ndarray,
    active_cells: np.ndarray,
    block_intervals: np.ndarray,
    rel_ev: np.ndarray | None = None,
    prev_rel_ev: np.ndarray | None = None,
    *,
    full_run: bool = False,
) -> np.ndarray:
    """bool[K, B]: cells in ``still_res`` coupled to ``active_cells`` within contiguous rescued runs (D05-12).

    Restricts rollback strictly to maximal contiguous runs of ``rescued[r]`` containing at least one cell in
    ``active_cells[r]`` (preserving unrelated rescued islands on the same founder row and on other rows).
    When ``full_run`` is False and ``rel_ev``/``prev_rel_ev`` are provided, also preserves genetically decoupled
    stable tails inside a long contiguous rescued run (symmetric shortest Morgan distance > ``_RELAPSE_DECOUPLE_MORGANS``
    from every active cell in the run, ``rel_ev <= _RELAPSE_STABLE_MARGIN``, and
    ``rel_ev - prev_rel_ev <= _RELAPSE_DRIFT_TOL``). Strictly chromosome-mirror, REF/ALT, and row-permutation
    symmetric in O(K * B) time.
    """
    k, n_blk = rescued.shape
    zone = np.zeros((k, n_blk), dtype=np.bool_)
    if k == 0 or n_blk == 0 or not np.any(still_res) or not np.any(active_cells):
        return zone
    check_decouple = (not full_run) and (rel_ev is not None) and (prev_rel_ev is not None)
    iv = np.asarray(block_intervals, dtype=np.float64)
    for r in range(k):
        if not np.any(active_cells[r]) or not np.any(still_res[r]):
            continue
        res_r = rescued[r]
        act_r = active_cells[r]
        st_r = still_res[r]
        b = 0
        while b < n_blk:
            if not res_r[b]:
                b += 1
                continue
            lo = b
            while b < n_blk and res_r[b]:
                b += 1
            hi = b
            if not np.any(act_r[lo:hi]) or not np.any(st_r[lo:hi]):
                continue
            if not check_decouple:
                zone[r, lo:hi] = st_r[lo:hi]
                continue
            assert rel_ev is not None and prev_rel_ev is not None
            run_len = hi - lo
            d_l = np.full(run_len, math.inf, dtype=np.float64)
            cur = math.inf
            for off in range(run_len):
                idx = lo + off
                if act_r[idx]:
                    cur = 0.0
                elif off > 0 and math.isfinite(cur):
                    step = float(iv[idx - 1]) if (idx - 1) < len(iv) else 0.0
                    cur += step if step > 0.0 else 0.0
                d_l[off] = cur
            d_r = np.full(run_len, math.inf, dtype=np.float64)
            cur = math.inf
            for off in range(run_len - 1, -1, -1):
                idx = lo + off
                if act_r[idx]:
                    cur = 0.0
                elif off + 1 < run_len and math.isfinite(cur):
                    step = float(iv[idx]) if idx < len(iv) else 0.0
                    cur += step if step > 0.0 else 0.0
                d_r[off] = cur
            dist = np.minimum(d_l, d_r)
            decoupled_stable = (
                (dist > _RELAPSE_DECOUPLE_MORGANS)
                & (rel_ev[r, lo:hi] <= _RELAPSE_STABLE_MARGIN)
                & ((rel_ev[r, lo:hi] - prev_rel_ev[r, lo:hi]) <= _RELAPSE_DRIFT_TOL)
            )
            zone[r, lo:hi] = st_r[lo:hi] & (~decoupled_stable)
    return zone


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


_default_fill_masked_emissions = _fill_masked_emissions


def _stream_cavity_subbins(
    h_masked: np.ndarray,
    gl_work: np.ndarray,
    obs_work: np.ndarray,
    law_work: np.ndarray,
    sub_starts: np.ndarray,
    sub_stops: np.ndarray,
    sub_intervals: np.ndarray,
    rate: float,
    unknown_mass: float,
    is_log: np.ndarray,
    sel_arr: np.ndarray,
    emit: Callable[[int, np.ndarray], None],
    *,
    budget: int,
    claim_threads: Callable[..., object],
    scratch=None,
) -> None:
    """Stream exact ``(N, S, S)`` cavity slices for sorted sub-bins ``sel_arr`` in ascending order using
    two levels of backward boundaries and one forward pass. Each bin is visited at most three times.

    ``scratch`` supplies array allocation and page release for excess outer boundaries.
    With no external scratch (direct numerical calls) these boundaries stay in memory.
    """
    m_sel = int(len(sel_arr))
    n = int(gl_work.shape[0])
    n_sub = int(len(sub_starts))
    if m_sel == 0 or n == 0 or n_sub == 0:
        return
    _claim = _bind_claim(claim_threads)
    s = int(h_masked.shape[0]) + 1
    per_slice_bytes = max(1, 8 * n * s * s)
    empty_f3 = np.empty((0, 0, 0), dtype=np.float64)
    empty_f4 = np.empty((0, 0, 0, 0), dtype=np.float64)
    empty_i1 = np.empty(0, dtype=np.int64)
    params = _prepare_hmm_params(s, float(unknown_mass), ro_view(sub_intervals), n_sub, float(rate))

    def _run_span(
        lo: int,
        hi: int,
        fwd_in: np.ndarray | None,
        bwd_in: np.ndarray | None,
        sel_offs: np.ndarray,
        mode: int,
        ckpt_slices: int,
    ) -> np.ndarray:
        span = hi - lo
        out_slices = len(sel_offs) if mode == 2 else 1
        rem_budget = max(1, int(budget) - (ckpt_slices + out_slices) * per_slice_bytes)
        span_budget = max(1, rem_budget // 3) if mode == 2 else rem_budget
        c_span = _cavity_sample_chunk_size(n, span, s, span_budget, include_em_full=False)
        blk_ids = np.arange(span, dtype=np.int64)
        st_s = np.ascontiguousarray(sub_starts[lo:hi], dtype=np.int64)
        sp_s = np.ascontiguousarray(sub_stops[lo:hi], dtype=np.int64)
        if mode == 1:
            out_state = np.empty((n, s, s), dtype=np.float64)
        elif fwd_in is None:
            out_state = empty_f3
        else:
            # Samples are independent. Each lane reads its incoming boundary before
            # replacing it, so both the cavity and forward-only passes can reuse it.
            out_state = fwd_in
        out_cav = np.empty((n, len(sel_offs), s, s), dtype=np.float64) if mode == 2 else empty_f4
        for s0 in range(0, n, c_span):
            s1 = min(n, s0 + c_span)
            log_em_c = np.empty((s1 - s0, span, s, s), dtype=np.float64)
            _claim(s1 - s0)
            _emission_grid_blocks(h_masked, gl_work[s0:s1], obs_work[s0:s1], law_work[s0:s1], st_s, sp_s, blk_ids, log_em_c)
            _claim(s1 - s0)
            lanes = min(s1 - s0, max(1, int(get_num_threads())))
            _cavity_span_lanes(
                log_em_c, sub_intervals, lo, hi, n_sub, float(rate), float(unknown_mass), is_log[s0:s1],
                empty_f3 if fwd_in is None else fwd_in[s0:s1],
                empty_f3 if bwd_in is None else bwd_in[s0:s1],
                sel_offs,
                out_state[s0:s1],
                out_cav[s0:s1] if mode == 2 else empty_f4,
                mode, lanes, params,
            )
            del log_em_c
        return out_state if mode in (0, 1) else out_cav

    slots = budget // per_slice_bytes
    if m_sel <= slots:
        out = _run_span(0, n_sub, None, None, sel_arr, 2, 0)
        for i, sb in enumerate(sel_arr):
            emit(int(sb), np.ascontiguousarray(out[:, i]))
        return

    # One forward slice, one contiguous callback copy, a slab of outputs, its
    # group's backward boundaries and the kernel's sample chunks. Even for a
    # tiny budget the working floor is independent of chromosome length.
    width = max(1, (slots - 2) // 3)
    group_width = width * width
    groups = (n_sub + group_width - 1) // group_width
    shape = (groups - 1, n, s, s)
    spill = scratch is not None and groups > 1
    checkpoints = scratch[0](shape, np.float64) if spill else np.empty(shape, np.float64)
    beta = None
    for g in range(groups - 1, 0, -1):
        lo, hi = g * group_width, min(n_sub, (g + 1) * group_width)
        beta = _run_span(lo, hi, None, beta, empty_i1, 1, 1)
        checkpoints[g - 1] = beta
        if spill:
            scratch[1](checkpoints[g - 1])
    del beta

    fwd = np.empty((n, s, s), np.float64)  # ignored at lo == 0
    pos = 0
    for g in range(groups):
        start, stop = g * group_width, min(n_sub, (g + 1) * group_width)
        # Reconstruct this group's boundaries backwards, then consume them
        # left-to-right. No parent frames or full-chromosome restarts.
        back = [None if g == groups - 1 else checkpoints[g]]
        starts = range(start, stop, width)
        for lo in reversed(starts[1:]):
            back.append(_run_span(lo, min(lo + width, stop), None, back[-1], empty_i1, 1, 1 + len(back)))
        for lo in starts:
            hi = min(lo + width, stop)
            first = pos
            while pos < m_sel and sel_arr[pos] < hi:
                pos += 1
            if first == pos:
                _run_span(lo, hi, fwd, None, empty_i1, 0, len(back))
                back.pop()
                continue
            offsets = np.ascontiguousarray(sel_arr[first:pos] - lo, dtype=np.int64)
            out = _run_span(lo, hi, fwd, back[-1], offsets, 2, len(back) + 1)
            back.pop()
            for j, sb in enumerate(sel_arr[first:pos]):
                emit(int(sb), np.ascontiguousarray(out[:, j]))
            del out
        if spill and g < groups - 1:
            scratch[1](checkpoints[g])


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
    claim_threads: Callable[..., object] = lambda: None,
    site_morgans: np.ndarray | None = None,
    subbins: CavitySubbins | None = None,
    on_cavity_chunk: Callable[[int, int, np.ndarray, np.ndarray], None] | None = None,
    on_cavity_subbin: Callable[[int, np.ndarray, UnmaskResult], None] | None = None,
    stream_budget_bytes: int | None = None,
    count_band_override: float | None = None,
    scratch=None,
    _pass1_cache: dict[str, object] | None = None,
) -> UnmaskResult:
    """Run iterative cavity-zipper unmasking on one assembled component.

    4D working memory is bounded via sample chunking to ``budget_bytes`` (``stream_budget_bytes``
    clamped to ``[1, _CAVITY_GRID_BUDGET_BYTES]``, default ``256 MiB``): when ``em_full``, ``cav``,
    and the auxiliary ``code=2`` buffers fit within ``budget_bytes``, all ``N`` samples are processed
    together; otherwise each iteration streams sample chunks of size
    ``_cavity_sample_chunk_size(..., include_em_full=True)`` (floor of 1 sample). When
    ``return_cavity=True`` and unmasking runs, only a single ``(N, B_sub, K+1, K+1)`` output array is
    materialized and filled in chunks.

    When ``site_morgans`` (or ``subbins``) is provided, blocks wider than ``cavity_max_bin_morgans``
    (default 0.005 M = 0.50 cM) are subdivided symmetrically into equal-Morgan sub-bins with exact
    own-span ``rho_b`` while masking decisions stay strictly at the whole-block level so duplicate
    rows never self-leak across sub-bins inside a duplicated block. Iteration reach scales in Morgans
    via ``zipper_iteration_budget`` (default 0.05 M = 5.0 cM clamped to [10, 40] blocks).

    Streaming keyword arguments (require ``return_cavity=False`` when callbacks are supplied; passing
    ``return_cavity=True`` together with ``on_cavity_chunk`` or ``on_cavity_subbin`` raises
    ``ValueError``):

    - ``on_cavity_chunk``: optional ``(s0, s1, cav_chunk, slots_chunk) -> None`` invoked in ascending
      sample-chunk order on the final mask with normalised ``(s1 - s0, B_sub, K+1, K+1)`` cavity
      weights and ``(s1 - s0, B_sub)`` ``int8`` background-copy slots (a single ``(0, N, ...)`` call
      when unchunked).
    - ``on_cavity_subbin``: optional ``(subbin, cav_subbin, result) -> None`` invoked in ascending
      sub-bin order on the final mask with each contiguous ``(N, K+1, K+1)`` cavity slice and the
      returned ``UnmaskResult`` (which carries ``cavity=None`` and populated ``slots`` and
      ``sub_carrier_mass``). On chunked and ``no_unmask`` streaming paths, slices are emitted via
      ``_stream_cavity_subbins`` using bounded slabs and at most three emission sweeps.
    - ``stream_budget_bytes``: optional positive byte cap clamped to
      ``[1, _CAVITY_GRID_BUDGET_BYTES]`` (default ``_CAVITY_GRID_BUDGET_BYTES``) governing sample
      chunking and slab streaming memory.
    - ``count_band_override``: optional float overriding ``parameters.background_count_band`` when
      computing background-copy ``slots`` in ``_carrier_weights``.

    Early-exit and ``no_unmask`` contract: when ``B < 1``, ``K < 1``, or ``N == 0``, returns
    immediately with zero unmasked cells, ``cavity=None``, and ``slots=None`` without invoking
    callbacks. When ``no_unmask`` holds (``B < 2`` or no block has ``mult >= 2``) with positive
    dimensions and neither callback is supplied, returns immediately with zero unmasked cells and
    ``cavity=None, slots=None``; when either callback is supplied (so ``return_cavity=False``),
    streams the unmasked baseline cavity chunks/sub-bins (unless ``B_sub == 0``) and returns
    ``cavity=None`` with populated ``slots`` and ``sub_carrier_mass``.
    """
    h_inf = np.ascontiguousarray(h_inf, dtype=np.int8)
    mult = np.asarray(mult, dtype=np.int64)
    starts = np.ascontiguousarray(starts, dtype=np.int64)
    stops = np.ascontiguousarray(stops, dtype=np.int64)
    intervals_morgans = np.ascontiguousarray(intervals_morgans, dtype=np.float64)
    k = int(h_inf.shape[0])
    bins = int(len(starts))
    n = int(gl.shape[0])

    budget_bytes = (
        _CAVITY_GRID_BUDGET_BYTES
        if stream_budget_bytes is None
        else min(_CAVITY_GRID_BUDGET_BYTES, max(1, int(stream_budget_bytes)))
    )
    has_callbacks = on_cavity_chunk is not None or on_cavity_subbin is not None
    if return_cavity and has_callbacks:
        raise ValueError(
            "cavity_zipper_unmask cannot combine return_cavity=True with on_cavity_chunk or on_cavity_subbin"
        )
    no_unmask = bins < 2 or not np.any(mult >= 2)
    if bins < 1 or k < 1 or n == 0 or (no_unmask and not has_callbacks):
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
    blk_sub_starts_cw = _require_cw(blk_sub_starts, np.int64)
    blk_sub_stops_cw = _require_cw(blk_sub_stops, np.int64)
    sub_intervals_cw = _require_cw(sub_intervals, np.float64)
    _claim = _bind_claim(claim_threads)

    expected_sub = np.zeros((n, n_sub)) if has_callbacks or return_cavity else None

    def block_means():
        if expected_sub is None or is_identity:
            return expected_sub
        out = np.zeros((n, bins))
        for bi in range(bins):
            lo, hi = int(blk_sub_starts_cw[bi]), int(blk_sub_stops_cw[bi])
            if hi > lo:
                sizes = (sub_stops[lo:hi] - sub_starts[lo:hi]).astype(np.float64)
                out[:, bi] = (expected_sub[:, lo:hi] @ sizes) / max(float(sizes.sum()), 1.0)
        return out

    if no_unmask:
        count_band_s = float(parameters.background_count_band if count_band_override is None else count_band_override)
        unmasked_z = np.zeros((k, bins), dtype=np.bool_)
        delta_z = np.zeros((k, bins), dtype=np.float64)
        if n_sub == 0:
            return UnmaskResult(
                unmasked_z, delta_z, np.zeros((k, bins), dtype=np.float64), None,
                np.zeros((n, bins), dtype=np.int8), 0, subbins=subbins,
                sub_carrier_mass=np.zeros((k, 0), dtype=np.float64), expected_bg_copies=block_means(),
            )
        slots_sub_s = np.empty((n, n_sub), dtype=np.int8)
        cm_sub_s = np.zeros((k, n_sub), dtype=np.float64)
        is_log_s = np.zeros(n, dtype=np.bool_)
        c_s = _cavity_sample_chunk_size(n, n_sub, k + 1, budget_bytes, include_em_full=False)
        for s0 in range(0, n, c_s):
            s1 = min(n, s0 + c_s)
            _claim(s1 - s0)
            cav_c, _ = _emission_grid(h_inf, gl[s0:s1], observed[s0:s1], law[s0:s1], sub_starts, sub_stops)
            _claim(s1 - s0)
            sl_c = _carrier_weights(
                cav_c, sub_intervals_cw, float(rate), float(unknown_mass), count_band_s,
                is_log_out=is_log_s[s0:s1], expected_out=expected_sub[s0:s1],
            )
            slots_sub_s[s0:s1] = sl_c
            cm_sub_s += _carrier_marginals(cav_c, k).sum(axis=0).T
            if on_cavity_chunk is not None:
                on_cavity_chunk(s0, s1, cav_c, sl_c)
            del cav_c, sl_c
        if is_identity:
            slots_s = slots_sub_s
            car_mass_s = cm_sub_s
        else:
            slots_s = _aggregate_subbin_slots(slots_sub_s, blk_sub_starts_cw, blk_sub_stops_cw)
            car_mass_s = np.zeros((k, bins), dtype=np.float64)
            for b_i in range(bins):
                sb0, sb1 = int(blk_sub_starts_cw[b_i]), int(blk_sub_stops_cw[b_i])
                if sb0 >= sb1:
                    continue
                if sb1 - sb0 == 1:
                    car_mass_s[:, b_i] = cm_sub_s[:, sb0]
                else:
                    w_sub = (sub_stops[sb0:sb1] - sub_starts[sb0:sb1]).astype(np.float64)
                    car_mass_s[:, b_i] = (cm_sub_s[:, sb0:sb1] * w_sub[None, :]).sum(axis=1) / max(
                        float(w_sub.sum()), 1.0
                    )
        res_s = UnmaskResult(
            unmasked_z, delta_z, car_mass_s, None, slots_s, 0, subbins=subbins, sub_carrier_mass=cm_sub_s,
            expected_bg_copies=block_means(),
        )
        if on_cavity_subbin is not None:
            _stream_cavity_subbins(
                h_inf, gl, observed, law, sub_starts, sub_stops, sub_intervals_cw,
                float(rate), float(unknown_mass), is_log_s, np.arange(n_sub, dtype=np.int64),
                lambda sb, cav_sb: on_cavity_subbin(sb, cav_sb, res_s),
                budget=budget_bytes, claim_threads=claim_threads, scratch=scratch,
            )
        return res_s

    sample_chunk = _cavity_sample_chunk_size(n, n_sub, k + 1, budget_bytes, include_em_full=True)
    chunked = sample_chunk < n
    need_stream = has_callbacks
    is_log: np.ndarray | None = None

    unmasked = np.ascontiguousarray(mult >= 2, dtype=np.bool_)
    seen_masks: set[bytes] = set()
    converged_iters = 0
    delta_own = np.zeros((k, bins), dtype=np.float64)
    delta_mix = np.zeros((k, bins), dtype=np.float64)
    car_mass = np.zeros((k, bins), dtype=np.float64)
    cm_sub = np.zeros((k, n_sub), dtype=np.float64)
    slots_sub: np.ndarray | None = None
    cav: np.ndarray | None = None
    cav_mask_key: bytes | None = None
    stats_partner_masked = False

    flip_threshold = float(parameters.unmask_log_odds)
    site_flip_floor = float(parameters.rescue_site_flip_floor)
    hurt_mass_ratio = float(parameters.rescue_hurt_mass_ratio)
    established_floor = float(parameters.established_carriers)
    zero_mass_cap = float(parameters.zero_carrier_mass)
    count_band = float(parameters.background_count_band if count_band_override is None else count_band_override)
    max_iters = zipper_iteration_budget(block_intervals, parameters)
    dup = mult >= 2
    sub_recomb = block_recombination_probability(sub_intervals_cw, float(rate), n_sub, spans_morgans=sub_spans)
    sub_weights = np.ascontiguousarray(sub_stops - sub_starts, dtype=np.float64)

    def _expand_mask(mask: np.ndarray) -> np.ndarray:
        return mask if is_identity else np.ascontiguousarray(mask[:, sub_to_block], dtype=np.bool_)

    def _finalize_stats(cm_s: np.ndarray, do_s: np.ndarray, dm_s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if is_identity:
            return cm_s, cm_s, do_s, dm_s
        cm_out, do_out, dm_out = _aggregate_subbin_stats(
            cm_s, do_s, dm_s, sub_starts, sub_stops, blk_sub_starts_cw, blk_sub_stops_cw
        )
        return cm_s, cm_out, do_out, dm_out

    h_work_state: list[tuple[np.ndarray, np.ndarray]] = []
    dirty_cache: dict[int, tuple[bytes, np.ndarray]] = {}

    if not chunked:
        _claim(n)
        em_full, em_unc, em_self_c2, em_c2_c2 = _emission_grid_with_code2_pair(h_inf, gl, observed, law, sub_starts, sub_stops)
        cav = np.empty_like(em_full)
        cav_em_sub: np.ndarray | None = None
        dirty_cache_budget = [0, min(_DIRTY_EM_CACHE_BYTES, int(em_full.nbytes))]
        inc_limit = _INC_CAVITY_CACHE_BYTES if stream_budget_bytes is None else budget_bytes
        has_zero_runs = (
            n > 0 and _cavity._zero_run_plan(sub_intervals_cw, float(rate), float(unknown_mass), k + 1, n_sub) is not None
        )
        use_inc = (
            (n_sub >= 4)
            and (5 * int(em_full.nbytes) <= inc_limit)
            and not has_zero_runs
            and (_carrier_weights is _default_carrier_weights)
            and (_fill_masked_emissions is _default_fill_masked_emissions)
        )
        log_em_cur: np.ndarray | None = None
        fwd_pred_inc: np.ndarray | None = None
        bwd_msg_inc: np.ndarray | None = None
        is_log_inc: np.ndarray | None = None
        slots_inc: np.ndarray | None = None
        dirty_lo_inc: np.ndarray | None = None
        dirty_hi_inc: np.ndarray | None = None
        inc_inited = False
        inc_unm_sub: np.ndarray | None = None
        last_dirty_sub = np.ones(n_sub, dtype=np.bool_)
        stats_cm_buf = np.zeros((k, n_sub), dtype=np.float64)
        stats_do_buf = np.zeros((k, n_sub), dtype=np.float64)
        stats_dm_buf = np.zeros((k, n_sub), dtype=np.float64)
        stats_valid = False
        stats_pm_prev: np.ndarray | None = None
        relapse_flip_cache: dict[str, object] = {}
        if use_inc:
            log_em_cur = em_full.copy()
            fwd_pred_inc = np.empty_like(em_full)
            bwd_msg_inc = np.empty_like(em_full)
            is_log_inc = np.zeros(n, dtype=np.bool_)
            slots_inc = np.empty((n, n_sub), dtype=np.int8)
            dirty_lo_inc = np.empty(n, dtype=np.int64)
            dirty_hi_inc = np.empty(n, dtype=np.int64)

        def _eval_stats(unm_sub: np.ndarray, *, partner_mask: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            nonlocal stats_valid, stats_pm_prev
            assert cav is not None
            if use_inc and _cavity_block_stats is _default_cavity_block_stats:
                if (not stats_valid) or (partner_mask != (stats_pm_prev is not None)):
                    need_bins = np.arange(n_sub, dtype=np.int64)
                else:
                    need_mask = last_dirty_sub.copy()
                    if partner_mask and stats_pm_prev is not None:
                        need_mask |= np.any(unm_sub != stats_pm_prev, axis=0)
                    need_bins = np.flatnonzero(need_mask).astype(np.int64)
                if len(need_bins):
                    _claim(len(need_bins))
                    _cavity_block_stats_bins(
                        cav, em_full, em_unc, em_self_c2, sub_recomb, need_bins,
                        stats_cm_buf, stats_do_buf, stats_dm_buf,
                        unmasked_sub=unm_sub if partner_mask else None,
                        em_c2_c2=em_c2_c2 if partner_mask else None,
                    )
                stats_valid = True
                stats_pm_prev = unm_sub.copy() if partner_mask else None
                last_dirty_sub[:] = False
                return _finalize_stats(stats_cm_buf.copy(), stats_do_buf.copy(), stats_dm_buf.copy())
            _claim(n_sub)
            cm_s, do_s, dm_s = _cavity_block_stats(
                cav,
                em_full,
                em_unc,
                em_self_c2,
                sub_recomb,
                em_c2_c2=em_c2_c2 if partner_mask else None,
                partner_unmasked_sub=unm_sub if partner_mask else None,
            )
            return _finalize_stats(cm_s, do_s, dm_s)

        def _fill_cav(unm_sub: np.ndarray, *, cache: bool = False) -> None:
            nonlocal cav_em_sub
            assert cav is not None
            _claim(n)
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

        def _update_log_em_inc(unm_sub: np.ndarray) -> np.ndarray:
            """Update ONLY changed sub-bins in persistent ``log_em_cur`` and return sorted changed indices."""
            assert log_em_cur is not None
            if not inc_inited or inc_unm_sub is None:
                changed = np.flatnonzero(np.any(unm_sub, axis=0)).astype(np.int64)
            else:
                changed = np.flatnonzero(np.any(unm_sub != inc_unm_sub, axis=0)).astype(np.int64)
            if not len(changed):
                return changed
            is_masked_ch = np.any(unm_sub[:, changed], axis=0)
            clean_ch = changed[~is_masked_ch]
            masked_ch = changed[is_masked_ch]
            if len(clean_ch):
                _copy_blocks(em_full, log_em_cur, np.ascontiguousarray(clean_ch, dtype=np.int64))
            if len(masked_ch):
                if not h_work_state:
                    h_work_state.append((h_inf.copy(), np.zeros((k, n_sub), dtype=np.bool_)))
                hw, hwm = h_work_state[0]
                for b_i in masked_ch:
                    b_int = int(b_i)
                    diff = unm_sub[:, b_int] != hwm[:, b_int]
                    if np.any(diff):
                        lo, hi = int(sub_starts[b_int]), int(sub_stops[b_int])
                        for r in np.flatnonzero(diff):
                            hw[r, lo:hi] = -1 if unm_sub[r, b_int] else h_inf[r, lo:hi]
                        hwm[diff, b_int] = unm_sub[diff, b_int]
                _claim(n)
                _emission_grid_blocks(
                    hw, gl, observed, law, sub_starts, sub_stops,
                    np.ascontiguousarray(masked_ch, dtype=np.int64), log_em_cur,
                )
            return changed

        def _refresh_cavity(unm_sub: np.ndarray, *, fill: bool = True) -> np.ndarray:
            nonlocal cav_em_sub, inc_inited, inc_unm_sub
            assert cav is not None
            if use_inc:
                assert log_em_cur is not None and fwd_pred_inc is not None and bwd_msg_inc is not None
                assert is_log_inc is not None and slots_inc is not None
                assert dirty_lo_inc is not None and dirty_hi_inc is not None
                exp_arr = np.empty((0, 0), dtype=np.float64) if expected_sub is None else expected_sub
                changed = _update_log_em_inc(unm_sub)
                _claim(n)
                lanes = min(int(n), max(1, int(get_num_threads())))
                if not inc_inited:
                    _inc_cavity_init_kernel(
                        log_em_cur, ro_view(sub_intervals_cw), float(rate), float(unknown_mass), count_band,
                        lanes, fwd_pred_inc, bwd_msg_inc, cav, slots_inc, is_log_inc, exp_arr,
                    )
                    inc_inited = True
                    inc_unm_sub = unm_sub.copy()
                    last_dirty_sub[:] = True
                elif len(changed):
                    c_lo, c_hi = int(changed[0]), int(changed[-1])
                    _inc_cavity_update_kernel(
                        log_em_cur, ro_view(sub_intervals_cw), float(rate), float(unknown_mass), count_band,
                        c_lo, c_hi, lanes, fwd_pred_inc, bwd_msg_inc, cav, slots_inc, is_log_inc, exp_arr,
                        dirty_lo_inc, dirty_hi_inc,
                    )
                    inc_unm_sub = unm_sub.copy()
                    b_lo = int(dirty_lo_inc.min()) if n > 0 else 0
                    b_hi = int(dirty_hi_inc.max()) if n > 0 else -1
                    if b_lo <= b_hi:
                        last_dirty_sub[b_lo : b_hi + 1] = True
                return slots_inc
            if fill:
                _fill_cav(unm_sub)
            _claim(n)
            cav_em_sub = None
            return _carrier_weights(cav, sub_intervals_cw, float(rate), float(unknown_mass), count_band,
                                    expected_out=expected_sub)

        def _run_mask_stats(
            unm_sub: np.ndarray,
            mask_key: bytes,
            *,
            partner_mask: bool,
            unm_mask: np.ndarray | None = None,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            nonlocal slots_sub, cav_mask_key, stats_partner_masked
            del unm_mask
            if cav_mask_key != mask_key:
                slots_sub = _refresh_cavity(unm_sub)
                cav_mask_key = mask_key
                stats_partner_masked = False
            if (not partner_mask) or (not stats_partner_masked):
                res_s = _eval_stats(unm_sub, partner_mask=partner_mask)
                stats_partner_masked = partner_mask
                return res_s
            return cm_sub, car_mass, delta_own, delta_mix

        def _run_rescue_pass(
            trial: np.ndarray, trial_sub: np.ndarray, active_blocks: np.ndarray, class_id: np.ndarray, eval_flip_mask: np.ndarray
        ):
            nonlocal cav_mask_key
            assert cav is not None
            trial_em_tmp: np.ndarray | None = None
            if np.any(trial):
                if use_inc:
                    # Preserve persistent cav / fwd_pred / bwd_msg / log_em_cur for the subsequent relapse loop.
                    trial_em_tmp = em_full.copy()
                    masked_t = np.flatnonzero(np.any(trial_sub, axis=0)).astype(np.int64)
                    if len(masked_t):
                        if not h_work_state:
                            h_work_state.append((h_inf.copy(), np.zeros((k, n_sub), dtype=np.bool_)))
                        hw, hwm = h_work_state[0]
                        for b_i in masked_t:
                            b_int = int(b_i)
                            diff = trial_sub[:, b_int] != hwm[:, b_int]
                            if np.any(diff):
                                lo, hi = int(sub_starts[b_int]), int(sub_stops[b_int])
                                for r in np.flatnonzero(diff):
                                    hw[r, lo:hi] = -1 if trial_sub[r, b_int] else h_inf[r, lo:hi]
                                hwm[diff, b_int] = trial_sub[diff, b_int]
                        _claim(n)
                        _emission_grid_blocks(hw, gl, observed, law, sub_starts, sub_stops, masked_t, trial_em_tmp)
                    rescue_log_em = trial_em_tmp
                else:
                    # Invalidate cav_mask_key before overwriting cav with trial emissions so the final
                    # sync block always restores cav/slots_sub/stats for the returned mask if nothing rescues.
                    cav_mask_key = None
                    _fill_cav(trial_sub)
                    rescue_log_em = cav
            else:
                # Empty trial mask equals unmasked baseline emissions: read em_full directly so cav
                # and cav_mask_key remain valid and no redundant 4D copy or final rebuild is needed.
                rescue_log_em = em_full
            _claim(n)
            res_r = _cavity_block_rescue(
                rescue_log_em,
                em_full,
                em_unc,
                em_self_c2,
                sub_recomb,
                sub_intervals_cw,
                float(rate),
                float(unknown_mass),
                blk_sub_starts_cw,
                blk_sub_stops_cw,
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
            del trial_em_tmp
            return res_r

        def _run_relapse_step(
            unm_sub: np.ndarray,
            key_v: bytes,
            act_res: np.ndarray,
            still_res: np.ndarray,
            *,
            unm_mask: np.ndarray | None = None,
        ):
            nonlocal slots_sub, cav_mask_key, stats_partner_masked
            del unm_mask
            assert cav is not None
            if use_inc and _accepts_kwarg(_whole_block_relapse_eval, "cached_inc"):
                assert log_em_cur is not None and fwd_pred_inc is not None and bwd_msg_inc is not None and is_log_inc is not None
                slots_sub = _refresh_cavity(unm_sub)
                cav_mask_key = key_v
                rel_dirty = last_dirty_sub.copy()
                _claim(n)
                cm_w, do_w, dm_w, pos_flip_v = _whole_block_relapse_eval(
                    log_em_cur,
                    em_full,
                    em_unc,
                    em_self_c2,
                    em_c2_c2,
                    unm_sub,
                    sub_recomb,
                    sub_weights,
                    sub_intervals_cw,
                    float(rate),
                    float(unknown_mass),
                    blk_sub_starts_cw,
                    blk_sub_stops_cw,
                    act_res,
                    h_inf,
                    gl,
                    observed,
                    law,
                    sub_starts,
                    sub_stops,
                    still_res,
                    site_flip_floor,
                    cached_inc=(fwd_pred_inc, bwd_msg_inc, cav, is_log_inc, relapse_flip_cache, rel_dirty),
                )
                stats_out = _eval_stats(unm_sub, partner_mask=True)
                stats_partner_masked = True
                return cm_w, do_w, dm_w, pos_flip_v, stats_out
            if use_inc:
                assert log_em_cur is not None
                _update_log_em_inc(unm_sub)
                em_for_rel = log_em_cur
            else:
                _fill_cav(unm_sub, cache=True)
                em_for_rel = cav
            # Evaluate exact whole-block cavity relapse stats + site-flip opposition directly on
            # masked log emissions BEFORE _carrier_weights overwrites cav in place (zero 3rd 4D tensor).
            _claim(n)
            cm_w, do_w, dm_w, pos_flip_v = _whole_block_relapse_eval(
                em_for_rel,
                em_full,
                em_unc,
                em_self_c2,
                em_c2_c2,
                unm_sub,
                sub_recomb,
                sub_weights,
                sub_intervals_cw,
                float(rate),
                float(unknown_mass),
                blk_sub_starts_cw,
                blk_sub_stops_cw,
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
            stats_out = _eval_stats(unm_sub, partner_mask=True)
            stats_partner_masked = True
            return cm_w, do_w, dm_w, pos_flip_v, stats_out

        def _sync_final_mask(final_unmasked: np.ndarray, final_key: bytes) -> None:
            nonlocal slots_sub, cm_sub, car_mass, delta_own, log_em_cur, fwd_pred_inc, bwd_msg_inc
            need_cav = cav_mask_key != final_key
            if need_cav or ((not stats_partner_masked) and np.any(final_unmasked)):
                unm_sub = _expand_mask(final_unmasked)
                if need_cav:
                    slots_sub = _refresh_cavity(unm_sub)
                cm_sub, car_mass, delta_own, _delta_mix = _eval_stats(unm_sub, partner_mask=True)
            dirty_cache.clear()
            relapse_flip_cache.clear()
            log_em_cur = None
            fwd_pred_inc = None
            bwd_msg_inc = None
    else:
        def _chunk_eval(
            unm_sub: np.ndarray,
            *,
            partner_mask: bool,
            cav_out: np.ndarray | None = None,
            slots_out: np.ndarray | None = None,
            is_log_out: np.ndarray | None = None,
            on_chunk: Callable[[int, int, np.ndarray, np.ndarray], None] | None = None,
            relapse_spec: tuple[np.ndarray, np.ndarray] | None = None,
            mask_key: bytes | None = None,
            unm_mask: np.ndarray | None = None,
        ):
            if _pass1_cache is not None:
                _pass1_cache.clear()
            cm_tot = np.zeros((k, n_sub), dtype=np.float64)
            do_tot = np.zeros((k, n_sub), dtype=np.float64)
            dm_tot = np.zeros((k, n_sub), dtype=np.float64)
            cm_w = do_w = dm_w = pos_flip_v = None
            rel_active = 0
            flip_acc: np.ndarray | None = None
            flip_entries: list[tuple[int, int, int, int]] = []
            dummy_cid: np.ndarray | None = None
            act_res = still_res = None
            if relapse_spec is not None:
                act_res, still_res = relapse_spec
                cm_w = np.zeros((k, bins), dtype=np.float64)
                do_w = np.zeros((k, bins), dtype=np.float64)
                dm_w = np.zeros((k, bins), dtype=np.float64)
                pos_flip_v = np.zeros((k, bins), dtype=np.float64)
                dummy_cid = np.full((k, bins), -1, dtype=np.int64)
                rel_active, n_flip, flip_entries = _wb_flip_layout(
                    act_res, blk_sub_starts_cw, blk_sub_stops_cw, dummy_cid,
                    sub_starts, sub_stops, still_res, n_sub, k, True,
                )
                if rel_active > 0 and n_flip > 0:
                    flip_acc = np.zeros(n_flip, dtype=np.float64)
            # Capture Pass-1 single-carrier stats (and optional budget-fitting active_cav) so chunked
            # gap_refit_component can reuse the converged cavity sweep instead of recomputing Pass 1.
            capture_p1 = (
                _pass1_cache is not None
                and partner_mask
                and mask_key is not None
                and unm_mask is not None
                and bool(np.any(unm_mask))
            )
            p1_active_subs: list[int] = []
            p1_sub_owner: list[int] = []
            p1_unm_rows_by_blk: dict[int, np.ndarray] = {}
            p1_active_cav: np.ndarray | None = None
            p1_is_log: np.ndarray | None = None
            p1_tot_m = p1_w_top = p1_w_second = p1_top_cnt = p1_top_s = p1_top_row = None
            eval_chunk = sample_chunk
            if capture_p1:
                assert unm_mask is not None
                p1_unm_blocks = np.flatnonzero(np.any(unm_mask, axis=0))
                for b_val in p1_unm_blocks:
                    b_int = int(b_val)
                    p1_unm_rows_by_blk[b_int] = np.flatnonzero(unm_mask[:, b_int])
                    for sb in range(int(blk_sub_starts_cw[b_int]), int(blk_sub_stops_cw[b_int])):
                        p1_active_subs.append(sb)
                        p1_sub_owner.append(b_int)
                m_act_p1 = len(p1_active_subs)
                if m_act_p1 > 0:
                    s_states = k + 1
                    per_slice_bytes = max(1, 8 * n * s_states * s_states)
                    per_sample_with_em = max(1, 8 * n_sub * (2 * s_states * s_states + s_states + 2))
                    if (m_act_p1 * per_slice_bytes + per_sample_with_em) <= budget_bytes:
                        p1_active_cav = np.empty((n, m_act_p1, s_states, s_states), dtype=np.float64)
                        eval_chunk = _cavity_sample_chunk_size(
                            n, n_sub, s_states, max(1, budget_bytes - int(p1_active_cav.nbytes)), include_em_full=True
                        )
                    p1_is_log = np.zeros(n, dtype=np.bool_) if is_log_out is None else is_log_out
                    p1_tot_m = np.zeros((m_act_p1, k), dtype=np.float64)
                    p1_w_top = np.full((m_act_p1, k), -np.inf, dtype=np.float64)
                    p1_w_second = np.full((m_act_p1, k), -np.inf, dtype=np.float64)
                    p1_top_cnt = np.zeros((m_act_p1, k), dtype=np.int64)
                    p1_top_s = np.full((m_act_p1, k), -1, dtype=np.int64)
                    p1_top_row = np.zeros((m_act_p1, k, s_states), dtype=np.float64)
                else:
                    capture_p1 = False
            # Pre-sync h_work once across all chunks so each chunk only runs _emission_grid_blocks.
            _sync_h_work(h_inf, unm_sub, sub_starts, sub_stops, h_work_state)
            hw, hwm = h_work_state[0] if h_work_state else (None, None)
            for s0 in range(0, n, eval_chunk):
                s1 = min(n, s0 + eval_chunk)
                gl_c, obs_c, law_c = gl[s0:s1], observed[s0:s1], law[s0:s1]
                _claim(s1 - s0)
                em_full_c, em_unc_c, em_self_c2_c, em_c2_c2_c = _emission_grid_with_code2_pair(
                    h_inf, gl_c, obs_c, law_c, sub_starts, sub_stops
                )
                cav_c = np.empty_like(em_full_c) if cav_out is None else cav_out[s0:s1]
                _claim(s1 - s0)
                _fill_masked_emissions(
                    h_inf, unm_sub, em_full_c, gl_c, obs_c, law_c, sub_starts, sub_stops, cav_c,
                    h_work=hw, h_work_mask=hwm,
                )
                if rel_active > 0:
                    assert act_res is not None and still_res is not None and dummy_cid is not None
                    assert cm_w is not None and do_w is not None and dm_w is not None
                    _claim(s1 - s0)
                    _l, _r, _c, cm_wc, do_wc, dm_wc, _pf = _run_wb_rescue(
                        cav_c, em_full_c, em_unc_c, em_self_c2_c, sub_recomb, sub_intervals_cw,
                        float(rate), float(unknown_mass), blk_sub_starts_cw, blk_sub_stops_cw,
                        act_res, dummy_cid, eval_all_rows=True, em_c2_c2=em_c2_c2_c,
                        partner_unmasked_sub=unm_sub, sub_weights=sub_weights, h_inf=h_inf,
                        gl=gl_c, observed=obs_c, law=law_c, sub_starts=sub_starts, sub_stops=sub_stops,
                        eval_flip_mask=still_res, site_flip_floor=site_flip_floor, ext_flip_acc=flip_acc,
                    )
                    cm_w += cm_wc
                    do_w += do_wc
                    dm_w += dm_wc
                _claim(s1 - s0)
                is_log_target = p1_is_log if capture_p1 else is_log_out
                sl_c = _carrier_weights(
                    cav_c, sub_intervals_cw, float(rate), float(unknown_mass), count_band,
                    is_log_out=None if is_log_target is None else is_log_target[s0:s1],
                    expected_out=expected_sub[s0:s1] if slots_out is not None else None,
                )
                if slots_out is not None:
                    slots_out[s0:s1] = sl_c
                if on_chunk is not None:
                    on_chunk(s0, s1, cav_c, sl_c)
                if capture_p1:
                    assert p1_tot_m is not None and p1_w_top is not None and p1_w_second is not None
                    assert p1_top_cnt is not None and p1_top_s is not None and p1_top_row is not None
                    _accumulate_pass1_chunk(
                        cav_c, s0, s1, k, p1_active_subs, p1_sub_owner, p1_unm_rows_by_blk,
                        p1_active_cav, p1_tot_m, p1_w_top, p1_w_second, p1_top_cnt, p1_top_s, p1_top_row,
                    )
                _claim(n_sub)
                cm_c, do_c, dm_c = _cavity_block_stats(
                    cav_c, em_full_c, em_unc_c, em_self_c2_c, sub_recomb,
                    em_c2_c2=em_c2_c2_c if partner_mask else None,
                    partner_unmasked_sub=unm_sub if partner_mask else None,
                )
                cm_tot += cm_c
                do_tot += do_c
                dm_tot += dm_c
                del em_full_c, em_unc_c, em_self_c2_c, em_c2_c2_c, cav_c, sl_c
            if flip_acc is not None and pos_flip_v is not None:
                _finalize_wb_flip(flip_acc, flip_entries, site_flip_floor, pos_flip_v)
            if capture_p1 and _pass1_cache is not None:
                _pass1_cache.update(
                    {
                        "mask_key": mask_key,
                        "active_subs_list": p1_active_subs,
                        "sub_owner": p1_sub_owner,
                        "unm_rows_by_blk": p1_unm_rows_by_blk,
                        "active_cav": p1_active_cav,
                        "is_log": p1_is_log,
                        "tot_m": p1_tot_m,
                        "w_top": p1_w_top,
                        "w_second": p1_w_second,
                        "top_cnt": p1_top_cnt,
                        "top_s": p1_top_s,
                        "top_row": p1_top_row,
                    }
                )
            return _finalize_stats(cm_tot, do_tot, dm_tot), (cm_w, do_w, dm_w, pos_flip_v)

        def _run_mask_stats(
            unm_sub: np.ndarray,
            mask_key: bytes,
            *,
            partner_mask: bool,
            unm_mask: np.ndarray | None = None,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            nonlocal cav_mask_key, stats_partner_masked
            if cav_mask_key == mask_key and (not partner_mask or stats_partner_masked):
                return cm_sub, car_mass, delta_own, delta_mix
            res_s, _ = _chunk_eval(unm_sub, partner_mask=partner_mask, mask_key=mask_key, unm_mask=unm_mask)
            cav_mask_key = mask_key
            stats_partner_masked = partner_mask
            return res_s

        def _run_rescue_pass(
            trial: np.ndarray, trial_sub: np.ndarray, active_blocks: np.ndarray, class_id: np.ndarray, eval_flip_mask: np.ndarray
        ):
            l_exc = np.zeros((k, bins), dtype=np.float64)
            r_exc = np.zeros((k, bins), dtype=np.float64)
            c_exc = np.zeros((k, bins), dtype=np.float64)
            do_wb = np.zeros((k, bins), dtype=np.float64)
            dm_wb = np.zeros((k, bins), dtype=np.float64)
            pos_flip_excess = np.zeros((k, bins), dtype=np.float64)
            n_act, n_flip, flip_entries = _wb_flip_layout(
                active_blocks, blk_sub_starts_cw, blk_sub_stops_cw, class_id,
                sub_starts, sub_stops, eval_flip_mask, n_sub, k, False,
            )
            if n_act == 0:
                return l_exc, r_exc, c_exc, do_wb, dm_wb, pos_flip_excess
            flip_acc = np.zeros(n_flip, dtype=np.float64) if n_flip > 0 else None
            has_trial = bool(np.any(trial))
            if has_trial:
                _sync_h_work(h_inf, trial_sub, sub_starts, sub_stops, h_work_state)
            hw, hwm = h_work_state[0] if h_work_state else (None, None)
            cached_cav = None if _pass1_cache is None else _pass1_cache.get("active_cav")
            rescue_chunk = (
                _cavity_sample_chunk_size(
                    n, n_sub, k + 1, max(1, budget_bytes - int(cached_cav.nbytes)), include_em_full=True
                )
                if isinstance(cached_cav, np.ndarray)
                else sample_chunk
            )
            for s0 in range(0, n, rescue_chunk):
                s1 = min(n, s0 + rescue_chunk)
                gl_c, obs_c, law_c = gl[s0:s1], observed[s0:s1], law[s0:s1]
                _claim(s1 - s0)
                em_full_c, em_unc_c, em_self_c2_c, em_c2_c2_c = _emission_grid_with_code2_pair(
                    h_inf, gl_c, obs_c, law_c, sub_starts, sub_stops
                )
                if has_trial:
                    cav_c = np.empty_like(em_full_c)
                    _claim(s1 - s0)
                    _fill_masked_emissions(
                        h_inf, trial_sub, em_full_c, gl_c, obs_c, law_c, sub_starts, sub_stops, cav_c,
                        h_work=hw, h_work_mask=hwm,
                    )
                    rescue_log_em_c = cav_c
                else:
                    cav_c = None
                    rescue_log_em_c = em_full_c
                _claim(s1 - s0)
                lc, rc, cc, _cmc, doc, dmc, _pf = _run_wb_rescue(
                    rescue_log_em_c, em_full_c, em_unc_c, em_self_c2_c, sub_recomb, sub_intervals_cw,
                    float(rate), float(unknown_mass), blk_sub_starts_cw, blk_sub_stops_cw,
                    active_blocks, class_id, eval_all_rows=False, em_c2_c2=em_c2_c2_c,
                    partner_unmasked_sub=trial_sub, sub_weights=sub_weights, h_inf=h_inf,
                    gl=gl_c, observed=obs_c, law=law_c, sub_starts=sub_starts, sub_stops=sub_stops,
                    eval_flip_mask=eval_flip_mask, site_flip_floor=site_flip_floor, ext_flip_acc=flip_acc,
                )
                l_exc += lc
                r_exc += rc
                c_exc += cc
                do_wb += doc
                dm_wb += dmc
                del em_full_c, em_unc_c, em_self_c2_c, em_c2_c2_c, cav_c, rescue_log_em_c
            if flip_acc is not None:
                _finalize_wb_flip(flip_acc, flip_entries, site_flip_floor, pos_flip_excess)
            return l_exc, r_exc, c_exc, do_wb, dm_wb, pos_flip_excess

        def _run_relapse_step(
            unm_sub: np.ndarray,
            key_v: bytes,
            act_res: np.ndarray,
            still_res: np.ndarray,
            *,
            unm_mask: np.ndarray | None = None,
        ):
            nonlocal cav_mask_key, stats_partner_masked
            stats_out, (cm_w, do_w, dm_w, pos_flip_v) = _chunk_eval(
                unm_sub, partner_mask=True, relapse_spec=(act_res, still_res), mask_key=key_v, unm_mask=unm_mask,
            )
            cav_mask_key = key_v
            stats_partner_masked = True
            return cm_w, do_w, dm_w, pos_flip_v, stats_out

        def _sync_final_mask(final_unmasked: np.ndarray, final_key: bytes) -> None:
            nonlocal cav, slots_sub, cm_sub, car_mass, delta_own, is_log
            need_stats = (cav_mask_key != final_key) or ((not stats_partner_masked) and np.any(final_unmasked))
            unm_sub = _expand_mask(final_unmasked)
            if need_stream:
                slots_sub = np.empty((n, n_sub), dtype=np.int8)
                is_log = np.zeros(n, dtype=np.bool_)
                if need_stats:
                    (cm_sub, car_mass, delta_own, _delta_mix), _ = _chunk_eval(
                        unm_sub, partner_mask=True, slots_out=slots_sub,
                        is_log_out=is_log, on_chunk=on_cavity_chunk,
                        mask_key=final_key, unm_mask=final_unmasked,
                    )
                    return
                h_masked = _sync_h_work(h_inf, unm_sub, sub_starts, sub_stops, h_work_state)
                c_s = _cavity_sample_chunk_size(n, n_sub, k + 1, budget_bytes, include_em_full=False)
                for s0 in range(0, n, c_s):
                    s1 = min(n, s0 + c_s)
                    _claim(s1 - s0)
                    cav_c, _ = _emission_grid(h_masked, gl[s0:s1], observed[s0:s1], law[s0:s1], sub_starts, sub_stops)
                    _claim(s1 - s0)
                    sl_c = _carrier_weights(
                        cav_c, sub_intervals_cw, float(rate), float(unknown_mass), count_band,
                        is_log_out=is_log[s0:s1], expected_out=expected_sub[s0:s1],
                    )
                    slots_sub[s0:s1] = sl_c
                    if on_cavity_chunk is not None:
                        on_cavity_chunk(s0, s1, cav_c, sl_c)
                    del cav_c, sl_c
                return
            if not return_cavity:
                if need_stats:
                    (cm_sub, car_mass, delta_own, _delta_mix), _ = _chunk_eval(
                        unm_sub, partner_mask=True, mask_key=final_key, unm_mask=final_unmasked,
                    )
                return
            # Caller requested return_cavity=True: materialize a single (N, B_sub, S, S) output array (1x instead of
            # 2x em_full + cav) and populate it in bounded sample chunks.
            cav = np.empty((n, n_sub, k + 1, k + 1), dtype=np.float64)
            slots_sub = np.empty((n, n_sub), dtype=np.int8)
            if need_stats:
                (cm_sub, car_mass, delta_own, _delta_mix), _ = _chunk_eval(
                    unm_sub, partner_mask=True, cav_out=cav, slots_out=slots_sub,
                    mask_key=final_key, unm_mask=final_unmasked,
                )
                return
            h_masked = _sync_h_work(h_inf, unm_sub, sub_starts, sub_stops, h_work_state)
            rem_budget = max(1, budget_bytes - int(cav.nbytes))
            c_s = min(
                _cavity_sample_chunk_size(n, n_sub, k + 1, rem_budget, include_em_full=False),
                _cavity_sample_chunk_size(n, n_sub, k + 1, budget_bytes, include_em_full=True),
            )
            for s0 in range(0, n, c_s):
                s1 = min(n, s0 + c_s)
                _claim(s1 - s0)
                em_c, _ = _emission_grid(h_masked, gl[s0:s1], observed[s0:s1], law[s0:s1], sub_starts, sub_stops)
                np.copyto(cav[s0:s1], em_c)
                del em_c
                _claim(s1 - s0)
                slots_sub[s0:s1] = _carrier_weights(
                    cav[s0:s1], sub_intervals_cw, float(rate), float(unknown_mass), count_band,
                    expected_out=expected_sub[s0:s1],
                )

    unmask_log_odds_f = float(parameters.unmask_log_odds)
    last_unmask_score = np.zeros((k, bins), dtype=np.float64)
    for it in range(max_iters):
        key = unmasked.tobytes()
        if key in seen_masks:
            break
        seen_masks.add(key)
        converged_iters = it + 1

        unm_sub = _expand_mask(unmasked)
        # A15-03 Pass-0 rule: mask unmasked partners via em_c2_c2 ONLY for it >= 1 (once genuine unmasks
        # remain rather than the Pass-0 simultaneous mask of every duplicate owner).
        use_pm = it >= 1
        cm_sub, car_mass, delta_own, delta_mix = _run_mask_stats(unm_sub, key, partner_mask=use_pm, unm_mask=unmasked)

        cand = dup | unmasked
        cand[:, 1:] |= unmasked[:, :-1]
        cand[:, :-1] |= unmasked[:, 1:]
        # Smooth empirical-Bayes carrier-support weighting (D05-03) + smooth hurt/zero-carrier score (D05-10).
        last_unmask_score = _unmask_cell_scores(
            delta_own, delta_mix, car_mass, dup, unmasked, unmask_log_odds_f, zero_mass_cap, established_floor
        )
        new_unmasked = cand & (last_unmask_score > 0.0)
        if np.array_equal(new_unmasked, unmasked):
            break
        unmasked = new_unmasked

    # Post-convergence whole-block two-sided symmetrized excess-mass rescue (V3b_STRICT_HURT_BH)
    # with exact internal Morgan propagation (A15-02), partner code=2 masking (A15-03), fused
    # site-flip opposition, smooth combined log-odds rescue score (D05-11), and monotone
    # whole-block relapse verification up to _relapse_round_budget(k) rounds (failing closed row-wise to
    # u_base with re-verification of remaining rescued rows if still relapsing when exhausted).
    u_base = unmasked
    relapse_budget_exhausted = False
    cand_rescue = u_base & dup
    if max_iters > 0 and np.any(cand_rescue):
        base_key = u_base.tobytes()
        u_base_sub = _expand_mask(u_base)
        if cav_mask_key != base_key or not stats_partner_masked:
            cm_sub, car_mass, delta_own, delta_mix = _run_mask_stats(
                u_base_sub, base_key, partner_mask=True, unm_mask=u_base
            )
        cm_b = car_mass
        do_b = delta_own
        dm_b = delta_mix

        active_blocks = np.ascontiguousarray(np.any(cand_rescue, axis=0), dtype=np.bool_)
        trial = u_base & (~dup)
        class_id = _allele_class_ids(h_inf, starts, stops, active_blocks, active_rows=~trial)
        if np.any(class_id >= 0):
            trial_sub = _expand_mask(trial)
            eval_flip_mask = np.ascontiguousarray(cand_rescue & (class_id >= 0), dtype=np.bool_)
            l_exc, r_exc, c_exc, do_wb, dm_wb, pos_flip_excess = _run_rescue_pass(
                trial, trial_sub, active_blocks, class_id, eval_flip_mask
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
            rescue_score = _rescue_log_odds_score(
                c_exc, l_exc, r_exc, is_bh, do_wb, dm_wb, pos_flip_excess, cm_b, do_b, dm_b,
                established_floor, flank_excess, unmask_log_odds_f, hurt_mass_ratio,
            )
            rescued = cand_rescue & (class_id >= 0) & (rescue_score > 0.0)
            if np.any(rescued):
                u_cur = u_base & (~rescued)
                relapse = np.zeros_like(u_cur)

                def _eval_relapse(u_mask: np.ndarray, still_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                    nonlocal cm_sub, car_mass, delta_own, delta_mix, converged_iters
                    key_v = u_mask.tobytes()
                    unm_sub = _expand_mask(u_mask)
                    act_res = np.ascontiguousarray(np.any(still_mask, axis=0), dtype=np.bool_)
                    cm_w, do_w, dm_w, pos_flip_v, (cm_sub, car_mass, delta_own, delta_mix) = _run_relapse_step(
                        unm_sub, key_v, act_res, still_mask, unm_mask=u_mask
                    )
                    converged_iters += 1

                    cm_chk, do_chk, dm_chk = car_mass, delta_own, delta_mix
                    if not is_identity:
                        wide_res = act_res & ((blk_sub_stops_cw - blk_sub_starts_cw) > 1)
                        if np.any(wide_res):
                            cm_chk, do_chk, dm_chk = car_mass.copy(), delta_own.copy(), delta_mix.copy()
                            cm_chk[:, wide_res] = cm_w[:, wide_res]
                            do_chk[:, wide_res] = do_w[:, wide_res]
                            dm_chk[:, wide_res] = dm_w[:, wide_res]

                    est_w_v = _established_weight(cm_chk, u_mask, established_floor)
                    own_scale = max(0.25 * unmask_log_odds_f, 0.5)
                    hurt_s_v = _softmin2((-do_chk - unmask_log_odds_f) / own_scale, (-dm_chk) / 1.0, tau=_SOFTMIN_TAU)
                    zero_s_v = (zero_mass_cap - cm_chk) / max(0.25 * zero_mass_cap, 0.05)
                    flip_s_v = (pos_flip_v - flip_threshold) / max(0.25 * flip_threshold, 0.5)
                    rel_ev = est_w_v[:, None] * np.maximum(np.maximum(hurt_s_v, zero_s_v), flip_s_v) - (1.0 - est_w_v[:, None]) * 2.0
                    return still_mask & (rel_ev > 0.0), rel_ev

                last_rel_ev: np.ndarray | None = None
                for _relapse_round in range(_relapse_round_budget(k)):
                    still_res = rescued & (~u_cur)
                    if not np.any(still_res):
                        break
                    relapse, cur_rel_ev = _eval_relapse(u_cur, still_res)
                    last_rel_ev = cur_rel_ev
                    if not np.any(relapse):
                        break
                    u_cur = u_cur | relapse
                else:
                    # Budget exhausted while rescued cells remain unverified after relapsing (D05-12):
                    # roll back only the actively relapsing contiguous run / coupled zone (preserving unrelated
                    # stable rescued islands and decoupled tails on the same founder row), then re-verify
                    # surviving rescued cells in <= K + 2 O(K) passes (O(N B_sub K^3)) so every kept rescued
                    # cell is relapse-free against the exact final mask u_cur.
                    still_res = rescued & (~u_cur)
                    if np.any(still_res):
                        relapse_budget_exhausted = True
                        # The last update may already have made every surviving
                        # rescue stable. Verify first, then roll back only around
                        # cells that still relapse with the current mask.
                        prev_clean_ev = last_rel_ev
                        for cleanup_idx in range(k + 2):
                            still_res = rescued & (~u_cur)
                            if not np.any(still_res):
                                break
                            extra_rel, cur_clean_ev = _eval_relapse(u_cur, still_res)
                            if not np.any(extra_rel):
                                break
                            u_cur = u_cur | extra_rel
                            still_after = rescued & (~u_cur)
                            if cleanup_idx == 0:
                                zone_c = _active_relapse_zone(
                                    rescued,
                                    still_after,
                                    extra_rel,
                                    block_intervals,
                                    cur_clean_ev,
                                    prev_clean_ev,
                                    full_run=False,
                                )
                                if np.any(zone_c):
                                    u_cur[zone_c] = u_base[zone_c]
                            elif cleanup_idx == 1:
                                run_c = _active_relapse_zone(
                                    rescued, still_after, extra_rel, block_intervals, full_run=True
                                )
                                if np.any(run_c):
                                    u_cur[run_c] = u_base[run_c]
                            else:
                                u_cur[np.any(extra_rel, axis=1)] = u_base[np.any(extra_rel, axis=1)]
                            prev_clean_ev = cur_clean_ev
                unmasked = u_cur

    # Recompute final cavity stats whenever the loop exited before evaluating the returned mask
    # (cycle break, max_iterations, relapse emptying rescued, relapse budget rollback, or rescue trial
    # overwriting cav), keeping delta_own/car_mass consistent regardless of return_cavity.
    _sync_final_mask(unmasked, unmasked.tobytes())

    if need_stream:
        assert slots_sub is not None
        if not chunked and on_cavity_chunk is not None:
            assert cav is not None
            on_cavity_chunk(0, n, cav, slots_sub)
        slots = slots_sub if is_identity else _aggregate_subbin_slots(slots_sub, blk_sub_starts_cw, blk_sub_stops_cw)
        res_stream = UnmaskResult(
            unmasked,
            delta_own,
            car_mass,
            None,
            slots,
            converged_iters,
            subbins=subbins,
            sub_carrier_mass=cm_sub,
            expected_bg_copies=block_means(),
            relapse_budget_exhausted=relapse_budget_exhausted,
        )
        if on_cavity_subbin is not None:
            if chunked:
                assert is_log is not None
                h_masked = _sync_h_work(h_inf, _expand_mask(unmasked), sub_starts, sub_stops, h_work_state)
                _stream_cavity_subbins(
                    h_masked, gl, observed, law, sub_starts, sub_stops, sub_intervals_cw,
                    float(rate), float(unknown_mass), is_log, np.arange(n_sub, dtype=np.int64),
                    lambda sb, cav_sb: on_cavity_subbin(sb, cav_sb, res_stream),
                    budget=budget_bytes, claim_threads=claim_threads, scratch=scratch,
                )
            else:
                assert cav is not None
                for sb in range(n_sub):
                    on_cavity_subbin(sb, np.ascontiguousarray(cav[:, sb], dtype=np.float64), res_stream)
        return res_stream

    if not return_cavity:
        return UnmaskResult(
            unmasked,
            delta_own,
            car_mass,
            None,
            None,
            converged_iters,
            subbins=subbins,
            relapse_budget_exhausted=relapse_budget_exhausted,
            unmask_score=last_unmask_score,
        )

    assert slots_sub is not None and cav is not None
    slots = slots_sub if is_identity else _aggregate_subbin_slots(slots_sub, blk_sub_starts_cw, blk_sub_stops_cw)
    return UnmaskResult(
        unmasked,
        delta_own,
        car_mass,
        cav,
        slots,
        converged_iters,
        subbins=subbins,
        sub_carrier_mass=cm_sub,
        relapse_budget_exhausted=relapse_budget_exhausted,
        expected_bg_copies=block_means(),
        unmask_score=last_unmask_score,
    )


def non_dropout_llr(
    gl_s: np.ndarray,
    obs_s: np.ndarray,
    q_r: np.ndarray,
    multi_blk: np.ndarray,
    orig_row: np.ndarray,
    partner_row: np.ndarray | None,
    nondrop_posterior: float,
    *,
    site_weights: np.ndarray | None = None,
) -> float:
    """Strictly 0/1 REF/ALT-equivariant smooth non-dropout log-likelihood ratio against ``orig_row`` (D05-13c, D05-14).

    Weights each observed differing site continuously by its refit certainty ``smoothstep((p_flip - 0.5) /
    (nondrop_posterior - 0.5)) * (2 * p_flip - 1)`` (zero at ``p_flip <= 0.5``, C^1 smooth across
    ``nondrop_posterior``, exact ``2 * p_flip - 1`` above it), excluding allelic-dropout / deletion-shadow
    sites (``HOM_over_HET``, where the refitted allele matches ``partner_row`` while ``orig_row`` differed).
    ``multi_blk`` is accepted for API compatibility; competing basins are already blended into ``q_r``
    by Boltzmann weights (D05-14).
    """
    del multi_blk
    span = max(float(nondrop_posterior) - 0.5, 1e-6)
    valid = obs_s & (orig_row >= 0)
    if partner_row is not None:
        valid = valid & (partner_row >= 0)
    if not np.any(valid):
        return 0.0
    lgl = np.log(np.maximum(gl_s, TINY_LIKELIHOOD))
    nd_llr = 0.0
    for off in np.flatnonzero(valid):
        o_a = int(orig_row[off])
        c_a = 1 - o_a
        p_flip = float(q_r[off]) if o_a == 0 else float(1.0 - q_r[off])
        if p_flip <= 0.5:
            continue
        if partner_row is not None:
            pa = int(partner_row[off])
            if c_a == pa and o_a != pa:
                continue
            delta = float(lgl[off, c_a + pa] - lgl[off, o_a + pa])
        else:
            delta = float(lgl[off, 2 * c_a] - lgl[off, 2 * o_a])
        w_q = _smoothstep_scalar((p_flip - 0.5) / span) * (2.0 * p_flip - 1.0)
        if site_weights is not None:
            w_q *= float(site_weights[off])
        nd_llr += w_q * delta
    return nd_llr


def _hom_over_het_llr(
    gl_s: np.ndarray,
    obs_s: np.ndarray,
    multi_blk: np.ndarray,
) -> float:
    """Strictly 0/1 REF/ALT-equivariant homozygous-over-heterozygous LLR for a (r, r) single carrier.

    Evaluates ``max(lgl[0], lgl[2]) - lgl[1]`` across all observed sites so balanced
    heterozygous sites (``q_r == 0.5``) are properly penalized rather than dropped.
    """
    del multi_blk
    valid = obs_s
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


def _carrier_dominance_weight(
    tot_m: float, w_top: float, w_second: float, min_m: float, max_m: float, top_w: float
) -> float:
    """Smooth C^1 carrier-dominance weight in [0, 1] centered on ``[min_m, max_m]``, ``top_w``, and sample tie gap (D05-13a,b)."""
    half_m = min(0.05, 0.25 * (max_m - min_m)) if max_m > min_m else 0.0
    lo_m = max(0.0, min_m - half_m)
    hi_m = max_m + half_m
    half_t = 0.05 if top_w > 0.0 else 0.0
    lo_t = max(0.0, top_w - half_t)
    if tot_m <= lo_m or tot_m >= hi_m or w_top <= lo_t or w_top <= w_second:
        return 0.0
    w_min = _smoothstep_scalar((tot_m - lo_m) / max(2.0 * half_m, 1e-12)) if half_m > 0.0 else 1.0
    w_max = _smoothstep_scalar((hi_m - tot_m) / max(2.0 * half_m, 1e-12)) if half_m > 0.0 else 1.0
    w_t = _smoothstep_scalar((w_top - lo_t) / max(2.0 * half_t, 1e-12)) if half_t > 0.0 else 1.0
    w_gap = _smoothstep_scalar((w_top - w_second) / 0.10) if math.isfinite(w_second) else 1.0
    return w_min * w_max * w_t * w_gap


def _partner_dominance(row: np.ndarray, r: int, k: int, unmasked: np.ndarray) -> tuple[tuple[int, ...], float]:
    """Taper the known-partner requirement across the same 0.10 gap as the sample tie.

    A tied or stronger unknown partner still cannot license a call. Equal
    known partners share the full scoring distribution irrespective of rank.
    """
    top = float(np.max(row))
    if top <= 0.0:
        return (), 0.0
    rival = max((float(w) for p, w in enumerate(row) if p >= k or (p != r and unmasked[p])), default=0.0)
    if top <= rival:
        return (), 0.0
    partners = tuple(int(p) for p in np.flatnonzero(row == top))
    return partners, _smoothstep_scalar((top - rival) / 0.10)


def dominant_single_carrier_subbin(
    w_s: np.ndarray,
    cav_sub: np.ndarray,
    r: int,
    k: int,
    unmasked_blk: np.ndarray,
    min_m: float,
    max_m: float,
    top_w: float,
) -> tuple[int, tuple[int, ...], np.ndarray | None, float]:
    """Return ``(s_top, tied_partners, partner_weights, w_car)`` for smooth partner-marginalized scoring (D05-13)."""
    if len(w_s) == 0:
        return -1, (), None, 0.0
    w_top = float(np.max(w_s))
    tot_m = float(w_s.sum())
    if len(w_s) >= 2:
        part = np.partition(w_s, len(w_s) - 2)
        w_second = float(part[len(w_s) - 2])
    else:
        w_second = -np.inf
    w_car = _carrier_dominance_weight(tot_m, w_top, w_second, min_m, max_m, top_w)
    if w_car <= 0.0:
        return -1, (), None, 0.0
    top_samples = np.flatnonzero(w_s == w_top)
    if len(top_samples) != 1:
        return -1, (), None, 0.0
    s_top = int(top_samples[0])
    w_rj_s = cav_sub[s_top, r, :] + cav_sub[s_top, :, r]
    w_rj_s[r] = cav_sub[s_top, r, r]
    partners, weight = _partner_dominance(w_rj_s, r, k, unmasked_blk)
    if weight <= 0.0:
        return -1, (), None, 0.0
    return s_top, partners, np.ascontiguousarray(w_rj_s, dtype=np.float64), w_car * weight


def _connected_scores(scores: list[float], weights: list[float]) -> list[float]:
    """Sum evidence connected to each bin through supported same-carrier bins.

    A contribution from v to u is multiplied by the product of dominance
    weights on the inclusive path between them. Two scans give all such
    sums in linear time. A zero weight splits a run continuously, a fully
    supported run gives the original total at every bin.
    """
    result = []
    left = 0.0
    for value, weight in zip(scores, weights, strict=True):
        left = weight * (value + left)
        result.append(left)
    right = 0.0
    for i in range(len(scores) - 1, -1, -1):
        result[i] += weights[i] * right
        right = weights[i] * (scores[i] + right)
    return result


def _score_single_carrier_runs(
    h_inf_blk: np.ndarray,
    active_rows: np.ndarray,
    intact_mask: np.ndarray,
    gl_blk: np.ndarray,
    obs_blk: np.ndarray,
    dom_by_row: dict[int, tuple],
    q_blk: np.ndarray,
    shell_blk: np.ndarray,
    multi_blk: np.ndarray,
    settings: np.ndarray,
    thr: float,
    nd_p: float,
    nd_min: float,
    s_starts: np.ndarray,
    s_stops: np.ndarray,
    *,
    unmasked_blk: np.ndarray | None = None,
    q_out: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate contiguous dominant-carrier sub-bin runs into smooth partner-marginalized LLRs and calls (D05-13)."""
    k, length = h_inf_blk.shape
    calls = np.full((k, length), -1, dtype=np.int8)
    passed = np.zeros(k, dtype=np.bool_)
    nd_llrs = np.zeros(k, dtype=np.float64)
    called_counts = np.zeros(k, dtype=np.int64)
    m_sub = int(len(s_starts))
    nd_span = max(float(nd_p) - 0.5, 1e-6)
    unm_mask = np.zeros(k, dtype=np.bool_) if unmasked_blk is None else np.asarray(unmasked_blk, dtype=np.bool_)

    def _partner_llr(s_top: int, r_int: int, p: int, is_intact: bool, u_lo: int, u_hi: int) -> float:
        if is_intact:
            if p != r_int:
                # Smoothly weight partner sites by refit confirmation confidence (D05-13c) so a stale
                # assembly error in h_inf_blk[p] receives 0 weight without a hard cliff at nd_p.
                h_p = h_inf_blk[p, u_lo:u_hi]
                q_p = q_blk[p, u_lo:u_hi]
                p_match = np.where(h_p == 1, q_p, np.where(h_p == 0, 1.0 - q_p, 0.0))
                p_conf = _smoothstep_arr((p_match - 0.5) / nd_span)
                return non_dropout_llr(
                    gl_blk[s_top, u_lo:u_hi],
                    obs_blk[s_top, u_lo:u_hi],
                    q_blk[r_int, u_lo:u_hi],
                    multi_blk[u_lo:u_hi],
                    h_p,
                    h_p,
                    nd_p,
                    site_weights=p_conf,
                )
            return _hom_over_het_llr(
                gl_blk[s_top, u_lo:u_hi], obs_blk[s_top, u_lo:u_hi], multi_blk[u_lo:u_hi]
            )
        p_row = h_inf_blk[p, u_lo:u_hi] if p != r_int else None
        return non_dropout_llr(
            gl_blk[s_top, u_lo:u_hi],
            obs_blk[s_top, u_lo:u_hi],
            q_blk[r_int, u_lo:u_hi],
            multi_blk[u_lo:u_hi],
            h_inf_blk[r_int, u_lo:u_hi],
            p_row,
            nd_p,
        )

    for r in active_rows:
        r_int = int(r)
        is_intact = bool(intact_mask[r_int])
        entry = dom_by_row[r_int]
        dom_sample = entry[0]
        dom_partners = entry[1]
        dom_pweights = entry[2] if len(entry) >= 3 else None
        dom_cweights = entry[3] if len(entry) >= 4 else None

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

            scores = []
            weights = []
            for u in range(i, j):
                u_lo, u_hi = int(s_starts[u]), int(s_stops[u])
                pw = None if dom_pweights is None else dom_pweights[u]
                w_car = 1.0 if dom_cweights is None else float(dom_cweights[u])
                if pw is not None:
                    # Continuous risk-averse partner marginalization (D05-13b):
                    # u_llr = -log(sum_p (pi_p / pi_max) * exp(-max(LLR_p, 0))) + sum_p pi_p * min(LLR_p, 0)
                    # Exact LLR_0 for a lone partner, exact 0.0 on a 50/50 tie with a deletion shadow,
                    # C^1 smooth across partner weights and LLR=0, strictly row-permutation invariant.
                    pw_tot = float(np.sum(pw))
                    pw_max = float(np.max(pw)) if len(pw) > 0 else 0.0
                    if pw_tot > 0.0 and pw_max > 0.0:
                        inv_tot = 1.0 / pw_tot
                        inv_max = 1.0 / pw_max
                        terms: list[tuple[float, float]] = []
                        neg_sum = 0.0
                        for p in range(len(pw)):
                            wp = float(pw[p])
                            if wp <= 0.0:
                                continue
                            pi_p = wp * inv_tot
                            if p >= k or (p != r_int and bool(unm_mask[p])):
                                p_llr = 0.0
                            else:
                                p_llr = _partner_llr(s_top, r_int, p, is_intact, u_lo, u_hi)
                            if p_llr < 0.0:
                                neg_sum += pi_p * p_llr
                                terms.append((wp * inv_max, 0.0))
                            else:
                                terms.append((wp * inv_max, p_llr))
                        # Sort terms by (ratio, llr) for bit-exact founder-row permutation invariance.
                        terms.sort()
                        max_arg = -math.inf
                        for ratio_p, pos_llr in terms:
                            arg = math.log(ratio_p) - pos_llr
                            if arg > max_arg:
                                max_arg = arg
                        acc = 0.0
                        for ratio_p, pos_llr in terms:
                            acc += math.exp((math.log(ratio_p) - pos_llr) - max_arg)
                        u_llr = -(max_arg + math.log(max(acc, 1e-300))) + neg_sum
                        if abs(u_llr) == 0.0:
                            u_llr = 0.0
                    else:
                        u_llr = 0.0
                else:
                    # Legacy 2-tuple dom_by_row (e.g. context_refit): conservative minimum across tied partners.
                    u_llr = float("inf")
                    for p in dom_partners[u]:
                        p_llr = _partner_llr(s_top, r_int, p, is_intact, u_lo, u_hi)
                        if p_llr < u_llr:
                            u_llr = p_llr
                scores.append(u_llr)
                weights.append(w_car)

            local = _connected_scores(scores, weights)
            peak = max(local)
            if peak > nd_min:
                passed[r_int] = True
                passed_llrs.append(peak)
            else:
                failed_llrs.append(peak)
            for u, score in enumerate(local, start=i):
                u_lo, u_hi = int(s_starts[u]), int(s_stops[u])
                w_nd = _smoothstep_scalar((score - nd_min) / _NONDROP_SHRINK_SCALE)
                for off in range(u_lo, u_hi):
                    qi = float(q_blk[r_int, off])
                    q_eff = 0.5 + w_nd * (qi - 0.5)
                    if q_out is not None:
                        q_out[r_int, off] = q_eff
                    if w_nd > 0.0 and (q_eff >= thr or (1.0 - q_eff) >= thr):
                        if not guard_withholds(q_eff, float(shell_blk[r_int, off]) * w_nd, thr, settings):
                            calls[r_int, off] = 1 if q_eff >= thr else 0
                            count += 1
            i = j

        if passed_llrs:
            nd_llrs[r_int] = float(sum(passed_llrs)) if nd_min >= 0.0 else float(max(passed_llrs))
        elif failed_llrs:
            nd_llrs[r_int] = float(max(failed_llrs))
        called_counts[r_int] = count

    return calls, passed, nd_llrs, called_counts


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
    dom_by_row: dict[int, tuple] | None = None,
    q_out: np.ndarray | None = None,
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

    if dom_by_row is not None:
        if sub_starts is not None and sub_stops is not None:
            s_starts = np.asarray(sub_starts, dtype=np.int64)
            s_stops = np.asarray(sub_stops, dtype=np.int64)
        else:
            s_starts = np.array([0], dtype=np.int64)
            s_stops = np.array([length], dtype=np.int64)
        if len(s_starts) == 0:
            return calls, passed, nd_llrs, called_counts
        return _score_single_carrier_runs(
            h_inf_blk, active_rows, intact_mask, gl_blk, obs_blk, dom_by_row,
            q_blk, shell_blk, multi_blk, settings, thr, nd_p, nd_min, s_starts, s_stops,
            unmasked_blk=unmasked_blk, q_out=q_out,
        )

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
    dom_by_row_w: dict[int, tuple] = {}
    for r in active_rows:
        r_int = int(r)
        dom_sample = [-1] * m_sub
        dom_partners: list[tuple[int, ...]] = [()] * m_sub
        dom_pweights: list[np.ndarray | None] = [None] * m_sub
        dom_cweights: list[float] = [0.0] * m_sub
        for u in range(m_sub):
            s_top, partners, pw, w_car = dominant_single_carrier_subbin(
                w_r[:, u, r_int], cav_sub[:, u], r_int, k, unmasked_blk, min_m, max_m, top_w
            )
            dom_sample[u] = s_top
            dom_partners[u] = partners
            dom_pweights[u] = pw
            dom_cweights[u] = w_car
        dom_by_row_w[r_int] = (dom_sample, dom_partners, dom_pweights, dom_cweights)

    return _score_single_carrier_runs(
        h_inf_blk, active_rows, intact_mask, gl_blk, obs_blk, dom_by_row_w,
        q_blk, shell_blk, multi_blk, settings, thr, nd_p, nd_min, s_starts, s_stops,
        unmasked_blk=unmasked_blk, q_out=q_out,
    )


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
            if dominant_single_carrier_subbin(w_r[:, u, r], cav_sub[:, u], int(r), k, unmasked_blk, min_m, max_m, top_w)[0] >= 0:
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


def _refit_unmasked_blocks_chunked(
    h_inf_work: np.ndarray,
    unmask: UnmaskResult,
    gl_work: np.ndarray,
    obs_work: np.ndarray,
    law_work: np.ndarray,
    starts: np.ndarray,
    stops: np.ndarray,
    intervals_morgans: np.ndarray,
    rate: float,
    unknown_mass: float,
    parameters: GapRefitParameters,
    settings: np.ndarray,
    claim_threads: Callable[..., object],
    calls: np.ndarray,
    posterior_alt: np.ndarray,
    nondrop_passed: np.ndarray,
    nondrop_llrs: np.ndarray,
    called_counts: np.ndarray,
    scratch=None,
    prefilled_pass1: dict[str, object] | None = None,
) -> None:
    """Refit unmasked single-carrier blocks without materializing the full ``(N, B_sub, S, S)`` cavity tensor.

    Pass 1 streams sample chunks (``<= _CAVITY_GRID_BUDGET_BYTES``) to compute exact single-carrier dominance
    (and captures ``active_cav`` in place when all unmasked sub-bins fit within budget), or reuses the final
    cavity sweep captured during ``cavity_zipper_unmask`` when ``prefilled_pass1`` matches ``unmask.unmasked``.
    Pass 2 runs only when eligible sub-bins were not captured, using a single chunked pass when they fit or
    two levels of backward checkpoints with bounded forward replay otherwise.
    """
    k = int(h_inf_work.shape[0])
    s = k + 1
    n = int(gl_work.shape[0])
    bins = int(len(starts))
    _claim = _bind_claim(claim_threads)
    sb_layout = unmask.subbins
    if sb_layout is None:
        sub_starts = starts
        sub_stops = stops
        sub_intervals = _require_cw(intervals_morgans, np.float64)
        blk_sub_starts = np.arange(bins, dtype=np.int64)
        blk_sub_stops = np.arange(1, bins + 1, dtype=np.int64)
    else:
        sub_starts = _require_cw(sb_layout.starts, np.int64)
        sub_stops = _require_cw(sb_layout.stops, np.int64)
        sub_intervals = _require_cw(sb_layout.intervals_morgans, np.float64)
        blk_sub_starts = sb_layout.block_sub_starts
        blk_sub_stops = sb_layout.block_sub_stops
    n_sub = int(len(sub_starts))
    count_band = float(parameters.background_count_band)
    budget = _CAVITY_GRID_BUDGET_BYTES

    unm_blocks = np.flatnonzero(np.any(unmask.unmasked, axis=0))
    h_masked = h_inf_work.copy()
    for b in unm_blocks:
        b_int = int(b)
        h_masked[unmask.unmasked[:, b_int], int(starts[b_int]) : int(stops[b_int])] = -1
    per_slice_bytes = max(1, 8 * n * s * s)
    per_sample_bytes = max(1, 8 * n_sub * s * s)

    use_prefilled = (
        prefilled_pass1 is not None
        and prefilled_pass1.get("mask_key") == unmask.unmasked.tobytes()
    )
    if use_prefilled:
        assert prefilled_pass1 is not None
        active_subs_list = prefilled_pass1["active_subs_list"]  # type: ignore[assignment]
        sub_owner = prefilled_pass1["sub_owner"]  # type: ignore[assignment]
        unm_rows_by_blk = prefilled_pass1["unm_rows_by_blk"]  # type: ignore[assignment]
        active_cav = prefilled_pass1["active_cav"]  # type: ignore[assignment]
        is_log = prefilled_pass1["is_log"]  # type: ignore[assignment]
        tot_m = prefilled_pass1["tot_m"]  # type: ignore[assignment]
        w_top = prefilled_pass1["w_top"]  # type: ignore[assignment]
        w_second = prefilled_pass1["w_second"]  # type: ignore[assignment]
        top_cnt = prefilled_pass1["top_cnt"]  # type: ignore[assignment]
        top_s = prefilled_pass1["top_s"]  # type: ignore[assignment]
        top_row = prefilled_pass1["top_row"]  # type: ignore[assignment]
        prefilled_pass1.clear()
        m_act = len(active_subs_list)
        if m_act == 0:
            return
        sub_to_act = {sb: idx for idx, sb in enumerate(active_subs_list)}
    else:
        active_subs_list = []
        sub_owner = []
        for b in unm_blocks:
            b_int = int(b)
            for sb in range(int(blk_sub_starts[b_int]), int(blk_sub_stops[b_int])):
                active_subs_list.append(sb)
                sub_owner.append(b_int)
        m_act = len(active_subs_list)
        if m_act == 0:
            return
        sub_to_act = {sb: idx for idx, sb in enumerate(active_subs_list)}
        capture_all = (m_act * per_slice_bytes + per_sample_bytes) <= budget
        active_cav = np.empty((n, m_act, s, s), dtype=np.float64) if capture_all else None
        is_log = np.zeros(n, dtype=np.bool_)

        tot_m = np.zeros((m_act, k), dtype=np.float64)
        w_top = np.full((m_act, k), -np.inf, dtype=np.float64)
        w_second = np.full((m_act, k), -np.inf, dtype=np.float64)
        top_cnt = np.zeros((m_act, k), dtype=np.int64)
        top_s = np.full((m_act, k), -1, dtype=np.int64)
        top_row = np.zeros((m_act, k, s), dtype=np.float64)
        unm_rows_by_blk = {int(b): np.flatnonzero(unmask.unmasked[:, int(b)]) for b in unm_blocks}

        pass1_budget = max(1, budget - (int(active_cav.nbytes) if active_cav is not None else 0))
        c_s = _cavity_sample_chunk_size(n, n_sub, s, pass1_budget, include_em_full=False)
        for s0 in range(0, n, c_s):
            s1 = min(n, s0 + c_s)
            _claim(s1 - s0)
            cav_c, _ = _emission_grid(h_masked, gl_work[s0:s1], obs_work[s0:s1], law_work[s0:s1], sub_starts, sub_stops)
            _claim(s1 - s0)
            _carrier_weights(cav_c, sub_intervals, float(rate), float(unknown_mass), count_band, is_log_out=is_log[s0:s1])
            _accumulate_pass1_chunk(
                cav_c, s0, s1, k, active_subs_list, sub_owner, unm_rows_by_blk,
                active_cav, tot_m, w_top, w_second, top_cnt, top_s, top_row,
            )
            del cav_c

    min_m = float(parameters.single_carrier_min_mass)
    max_m = float(parameters.single_carrier_max_mass)
    top_w = float(parameters.single_carrier_top_weight)
    thr = float(parameters.posterior_threshold)
    nd_p = float(parameters.nondrop_posterior)
    nd_min = float(parameters.nondrop_min_llr)
    no_intact = np.zeros(k, dtype=np.bool_)

    dom_by_block: dict[int, dict[int, tuple]] = {}
    last_elig_sb_of_block: dict[int, int] = {}
    sb_to_block: dict[int, int] = {}
    elig_subs_list: list[int] = []
    for b in unm_blocks:
        b_int = int(b)
        lo, hi = int(starts[b_int]), int(stops[b_int])
        unm_blk = unmask.unmasked[:, b_int]
        sb0, sb1 = int(blk_sub_starts[b_int]), int(blk_sub_stops[b_int])
        m_b = sb1 - sb0
        blk_dom: dict[int, tuple] = {}
        for r in unm_rows_by_blk[b_int]:
            blk_dom[int(r)] = ([-1] * m_b, [()] * m_b, [None] * m_b, [0.0] * m_b)
        blk_elig: list[int] = []
        for u_off, sb in enumerate(range(sb0, sb1)):
            u_idx = sub_to_act[sb]
            sb_ok = False
            for r in unm_rows_by_blk[b_int]:
                r_int = int(r)
                tm = float(tot_m[u_idx, r_int])
                wt = float(w_top[u_idx, r_int])
                ws = float(w_second[u_idx, r_int])
                st = int(top_s[u_idx, r_int])
                w_car = _carrier_dominance_weight(tm, wt, ws, min_m, max_m, top_w)
                if w_car <= 0.0 or top_cnt[u_idx, r_int] != 1 or st < 0:
                    continue
                row = top_row[u_idx, r_int]
                partners, partner_weight = _partner_dominance(row, r_int, k, unm_blk)
                if partner_weight <= 0.0:
                    continue
                blk_dom[r_int][0][u_off] = st
                blk_dom[r_int][1][u_off] = partners
                blk_dom[r_int][2][u_off] = np.ascontiguousarray(row, dtype=np.float64)
                blk_dom[r_int][3][u_off] = w_car * partner_weight
                sb_ok = True
            if sb_ok:
                blk_elig.append(sb)
        if not blk_elig:
            calls[unm_blk, lo:hi] = -1
            continue
        dom_by_block[b_int] = blk_dom
        last_elig_sb_of_block[b_int] = blk_elig[-1]
        for sb in blk_elig:
            sb_to_block[sb] = b_int
            elig_subs_list.append(sb)

    del tot_m, w_top, w_second, top_cnt, top_s, top_row
    if not elig_subs_list:
        return

    cur_blk = -1
    q_blk: np.ndarray | None = None
    shell_blk: np.ndarray | None = None
    multi_blk: np.ndarray | None = None

    def _emit_subbin(sb: int, cav_sb: np.ndarray) -> None:
        nonlocal cur_blk, q_blk, shell_blk, multi_blk
        b_int = sb_to_block[sb]
        lo, hi = int(starts[b_int]), int(stops[b_int])
        if b_int != cur_blk:
            cur_blk = b_int
            blk_len = hi - lo
            q_blk = np.full((k, blk_len), 0.5, dtype=np.float64)
            shell_blk = np.zeros((k, blk_len), dtype=np.float64)
            multi_blk = np.zeros(blk_len, dtype=np.bool_)
        assert q_blk is not None and shell_blk is not None and multi_blk is not None
        sb_lo, sb_hi = int(sub_starts[sb]), int(sub_stops[sb])
        _claim(sb_hi - sb_lo)
        q_sb, shell_sb, multi_sb = _refit_block_sites(gl_work, obs_work, cav_sb, law_work, sb_lo, sb_hi, settings)
        q_blk[:, sb_lo - lo : sb_hi - lo] = q_sb
        shell_blk[:, sb_lo - lo : sb_hi - lo] = shell_sb
        multi_blk[sb_lo - lo : sb_hi - lo] = multi_sb
        if sb == last_elig_sb_of_block[b_int]:
            sb0, sb1 = int(blk_sub_starts[b_int]), int(blk_sub_stops[b_int])
            rel_starts = sub_starts[sb0:sb1] - lo
            rel_stops = sub_stops[sb0:sb1] - lo
            q_eff_blk = q_blk.copy()
            blk_calls, blk_passed, blk_nd, blk_cnt = _score_single_carrier_runs(
                h_inf_work[:, lo:hi], unm_rows_by_blk[b_int], no_intact, gl_work[:, lo:hi], obs_work[:, lo:hi],
                dom_by_block.pop(b_int), q_blk, shell_blk, multi_blk, settings, thr, nd_p, nd_min, rel_starts, rel_stops,
                unmasked_blk=unmask.unmasked[:, b_int], q_out=q_eff_blk,
            )
            for r in unm_rows_by_blk[b_int]:
                calls[r, lo:hi] = blk_calls[r]
                posterior_alt[r, lo:hi] = q_eff_blk[r]
                nondrop_passed[r, b_int] = blk_passed[r]
                nondrop_llrs[r, b_int] = blk_nd[r]
                called_counts[r, b_int] = blk_cnt[r]
            cur_blk = -1
            q_blk = shell_blk = multi_blk = None

    if active_cav is not None:
        for sb in elig_subs_list:
            _emit_subbin(sb, np.ascontiguousarray(active_cav[:, sub_to_act[sb]], dtype=np.float64))
        return

    if len(elig_subs_list) * per_slice_bytes + per_sample_bytes <= budget:
        elig_cav = np.empty((n, len(elig_subs_list), s, s), dtype=np.float64)
        pass2_budget = max(1, budget - int(elig_cav.nbytes))
        c_s2 = _cavity_sample_chunk_size(n, n_sub, s, pass2_budget, include_em_full=False)
        for s0 in range(0, n, c_s2):
            s1 = min(n, s0 + c_s2)
            _claim(s1 - s0)
            cav_c, _ = _emission_grid(h_masked, gl_work[s0:s1], obs_work[s0:s1], law_work[s0:s1], sub_starts, sub_stops)
            _claim(s1 - s0)
            _carrier_weights(cav_c, sub_intervals, float(rate), float(unknown_mass), count_band)
            for j, sb in enumerate(elig_subs_list):
                elig_cav[s0:s1, j] = cav_c[:, sb]
            del cav_c
        for j, sb in enumerate(elig_subs_list):
            _emit_subbin(sb, np.ascontiguousarray(elig_cav[:, j], dtype=np.float64))
        return

    _stream_cavity_subbins(
        h_masked, gl_work, obs_work, law_work, sub_starts, sub_stops, sub_intervals,
        float(rate), float(unknown_mass), is_log, np.asarray(elig_subs_list, dtype=np.int64),
        _emit_subbin, budget=budget, claim_threads=claim_threads, scratch=scratch,
    )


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
    claim_threads: Callable[..., object] = lambda: None,
    site_morgans: np.ndarray | None = None,
    owns_gl: bool = False,
    owns_cohort: bool = False,
    scratch=None,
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

    subbins = (
        build_cavity_subbins(starts, stops, site_morgans, max_bin_morgans=float(parameters.cavity_max_bin_morgans))
        if site_morgans is not None
        else None
    )
    n_sub = bins if subbins is None else int(len(subbins.starts))
    n_samples = int(gl_work.shape[0])
    want_chunked = _cavity_sample_chunk_size(n_samples, n_sub, k + 1, _CAVITY_GRID_BUDGET_BYTES, include_em_full=True) < n_samples
    pass1_cache: dict[str, object] | None = {} if want_chunked else None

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
        return_cavity=not want_chunked,
        claim_threads=claim_threads,
        site_morgans=site_morgans,
        subbins=subbins,
        _pass1_cache=pass1_cache,
    )

    calls = h_rel_work.copy()
    posterior_alt = np.full((k, length), 0.5, dtype=np.float64)
    nondrop_passed = np.zeros((k, bins), dtype=np.bool_)
    nondrop_llrs = np.zeros((k, bins), dtype=np.float64)
    called_counts = np.zeros((k, bins), dtype=np.int64)

    if np.any(unmask.unmasked) and unmask.cavity is None:
        _refit_unmasked_blocks_chunked(
            h_inf_work,
            unmask,
            gl_work,
            obs_work,
            law_work,
            starts,
            stops,
            intervals_morgans,
            rate,
            unknown_mass,
            parameters,
            SitePosteriorParameters().vector(reverse),
            claim_threads,
            calls,
            posterior_alt,
            nondrop_passed,
            nondrop_llrs,
            called_counts,
            scratch=scratch,
            prefilled_pass1=pass1_cache,
        )
    elif np.any(unmask.unmasked):
        assert unmask.cavity is not None
        _claim = _bind_claim(claim_threads)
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
                _claim(hi - lo)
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
                    _claim(sb_hi - sb_lo)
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

            q_eff_blk = q_blk.copy()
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
                q_out=q_eff_blk,
            )
            for r in np.flatnonzero(unm_blk):
                calls[r, lo:hi] = blk_calls[r]
                posterior_alt[r, lo:hi] = q_eff_blk[r]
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
        relapse_budget_exhausted=unmask.relapse_budget_exhausted,
    )
