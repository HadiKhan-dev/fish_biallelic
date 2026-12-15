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
    _CODE_PAIR_TERM,
    _EMISSION_TERMS,
    _MIN_EDGE_FLOOR,
    _MIN_NORMAL,
    CavitySubbins,
    _carrier_weights,
    _ceil_snap,
    _copy_blocks,
    _emission_grid_blocks,
    _emission_grid_with_code2_pair,
    _fill_site_terms,
    _founder_bin_delta,
    _lse_2d,
    _redraw_backward_log,
    _redraw_forward_log,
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


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _redraw_forward_into(src, pi, r, row_sum, col_sum, dst):
    """Allocation-free symmetric linear forward redraw step into ``dst`` (A15-12)."""
    s = len(pi)
    total = 0.0
    for i in range(s):
        rs = 0.0
        for j in range(s):
            rs += src[i, j]
        row_sum[i] = rs
        total += rs
    for j in range(s):
        cs = 0.0
        for i in range(s):
            cs += src[i, j]
        col_sum[j] = cs
    omr = 1.0 - r
    c_stay = omr * omr
    c_one = r * omr
    c_two = r * r * total
    for i in range(s):
        pi_i = pi[i]
        rs_i = row_sum[i]
        for j in range(s):
            dst[i, j] = (
                c_stay * src[i, j]
                + c_one * (rs_i * pi[j] + pi_i * col_sum[j])
                + c_two * pi_i * pi[j]
            )


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _redraw_backward_into(src, pi, r, row_sum, col_sum, dst):
    """Allocation-free symmetric linear backward redraw step into ``dst`` (A15-12)."""
    s = len(pi)
    total = 0.0
    for i in range(s):
        rs = 0.0
        for j in range(s):
            rs += src[i, j] * pi[j]
        row_sum[i] = rs
        total += pi[i] * rs
    for j in range(s):
        cs = 0.0
        for i in range(s):
            cs += pi[i] * src[i, j]
        col_sum[j] = cs
    omr = 1.0 - r
    c_stay = omr * omr
    c_one = r * omr
    c_two = r * r * total
    for i in range(s):
        rs_i = row_sum[i]
        for j in range(s):
            dst[i, j] = c_stay * src[i, j] + c_one * (rs_i + col_sum[j]) + c_two


@kernel(overloads=(), cache=True, nogil=True)
def _wb_forward_linear_sample(
    log_em, sample, pi, pi_outer, r_arr, start_sub_to_active, predicted, x, x_next, row_sum, col_sum
):
    """Linear-space forward sweep for one sample, recording predicted matrices at active block starts."""
    n_sub = log_em.shape[1]
    s = len(pi)
    for i in range(s):
        for j in range(s):
            x[i, j] = pi_outer[i, j]
    for u in range(n_sub):
        if u:
            _redraw_forward_into(x, pi, r_arr[u - 1], row_sum, col_sum, x_next)
            for i in range(s):
                for j in range(s):
                    x[i, j] = x_next[i, j]
        a_start = start_sub_to_active[u]
        if a_start >= 0:
            for i in range(s):
                for j in range(s):
                    predicted[a_start, i, j] = x[i, j]
        m_e = -np.inf
        for i in range(s):
            if pi[i] > 0.0:
                for j in range(s):
                    if pi[j] > 0.0:
                        v = log_em[sample, u, i, j]
                        if math.isnan(v) or v == np.inf:
                            return False
                        if v > m_e:
                            m_e = v
        if not math.isfinite(m_e):
            return False
        tot = 0.0
        for i in range(s):
            for j in range(s):
                if pi[i] > 0.0 and pi[j] > 0.0:
                    v = log_em[sample, u, i, j]
                    ev = 0.0 if v == -np.inf else math.exp(v - m_e)
                else:
                    ev = 0.0
                xv = x[i, j] * ev
                x[i, j] = xv
                tot += xv
        if not (tot > _MIN_NORMAL and math.isfinite(tot)):
            return False
        inv_tot = 1.0 / tot
        for i in range(s):
            for j in range(s):
                x[i, j] *= inv_tot
    return True


@kernel(overloads=(), cache=True, nogil=True)
def _wb_forward_log_sample(
    log_em, sample, pi, log_pi, intervals_morgans, rate, start_sub_to_active, predicted, x, log_e
):
    """Exact log-space forward sweep fallback for one sample."""
    n_sub = log_em.shape[1]
    s = len(pi)
    for i in range(s):
        for j in range(s):
            x[i, j] = log_pi[i] + log_pi[j]
    for u in range(n_sub):
        if u:
            x = _redraw_forward_log(x, log_pi, rate * intervals_morgans[u - 1])
        a_start = start_sub_to_active[u]
        if a_start >= 0:
            for i in range(s):
                for j in range(s):
                    predicted[a_start, i, j] = x[i, j]
        m_e = -np.inf
        for i in range(s):
            if pi[i] > 0.0:
                for j in range(s):
                    if pi[j] > 0.0:
                        v = log_em[sample, u, i, j]
                        if v > m_e:
                            m_e = v
        if math.isfinite(m_e):
            for i in range(s):
                for j in range(s):
                    if pi[i] > 0.0 and pi[j] > 0.0:
                        log_e[i, j] = log_em[sample, u, i, j] - m_e
                    else:
                        log_e[i, j] = -np.inf
        else:
            for i in range(s):
                for j in range(s):
                    log_e[i, j] = 0.0 if (pi[i] > 0.0 and pi[j] > 0.0) else -np.inf
        for i in range(s):
            for j in range(s):
                x[i, j] += log_e[i, j]
        lse_x = _lse_2d(x)
        if math.isfinite(lse_x):
            for i in range(s):
                for j in range(s):
                    x[i, j] -= lse_x
        else:
            for i in range(s):
                for j in range(s):
                    x[i, j] = log_pi[i] + log_pi[j]


@kernel(overloads=(), cache=True, nogil=True)
def _wb_accum_lr_excess(l_mat, r_mat, cls_offsets, mem_offsets, cls_members, a_hit, s, off, l_buf, r_buf):
    """Exact O(K * S) top-1/top-2 scan for strictly-left L and strictly-right R excess masses."""
    c_start = cls_offsets[a_hit]
    c_stop = cls_offsets[a_hit + 1]
    for cls_i in range(c_start, c_stop):
        m0 = mem_offsets[cls_i]
        m1 = mem_offsets[cls_i + 1]
        dl1 = -1.0
        dl2 = -1.0
        dl_arg = -1
        dr1 = -1.0
        dr2 = -1.0
        dr_arg = -1
        for idx_m in range(m0, m1):
            t = cls_members[idx_m]
            vl = l_mat[t, t]
            if vl > dl1:
                dl2 = dl1
                dl1 = vl
                dl_arg = t
            elif vl > dl2:
                dl2 = vl
            vr = r_mat[t, t]
            if vr > dr1:
                dr2 = dr1
                dr1 = vr
                dr_arg = t
            elif vr > dr2:
                dr2 = vr
        for j in range(s):
            cl1 = -1.0
            cl2 = -1.0
            cl_arg = -1
            cr1 = -1.0
            cr2 = -1.0
            cr_arg = -1
            for idx_m in range(m0, m1):
                t = cls_members[idx_m]
                vl = l_mat[t, j]
                if vl > cl1:
                    cl2 = cl1
                    cl1 = vl
                    cl_arg = t
                elif vl > cl2:
                    cl2 = vl
                vr = r_mat[t, j]
                if vr > cr1:
                    cr2 = cr1
                    cr1 = vr
                    cr_arg = t
                elif vr > cr2:
                    cr2 = vr
            for idx_m in range(m0, m1):
                r = cls_members[idx_m]
                other_l = cl2 if r == cl_arg else cl1
                other_r = cr2 if r == cr_arg else cr1
                if j == r:
                    od_l = dl2 if r == dl_arg else dl1
                    if od_l > other_l:
                        other_l = od_l
                    od_r = dr2 if r == dr_arg else dr1
                    if od_r > other_r:
                        other_r = od_r
                    wl = l_mat[r, r]
                    if wl > other_l:
                        l_buf[off, r, a_hit] += wl - other_l
                    wr = r_mat[r, r]
                    if wr > other_r:
                        r_buf[off, r, a_hit] += wr - other_r
                else:
                    wl = l_mat[r, j]
                    if wl > other_l:
                        l_buf[off, r, a_hit] += 2.0 * (wl - other_l)
                    wr = r_mat[r, j]
                    if wr > other_r:
                        r_buf[off, r, a_hit] += 2.0 * (wr - other_r)


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _partner_bin_delta(
    c_mat, em_full, em_unc, em_self_c2, em_c2_c2, partner_unmasked_sub, apply_partner_mask, sample, u, r, k, s, ls, lsw
):
    """Route one (sample, sub-bin, founder) delta to the shared ``cavity._founder_bin_delta`` (A15-03).

    ``apply_partner_mask`` selects the partner-masked form (already-unmasked partners scored as panel-mean code=2
    via ``em_c2_c2``); it is False only on Pass 0, matching ``_cavity_block_stats``. ``c_mat`` is exactly
    symmetrized by the caller, so ``c[r, j] + c[j, r] == 2 * c[r, j]`` bit for bit.
    """
    if apply_partner_mask:
        return _founder_bin_delta(c_mat, em_full, em_unc, em_self_c2, partner_unmasked_sub, em_c2_c2, sample, u, r, k, s, ls, lsw)
    return _founder_bin_delta(c_mat, em_full, em_unc, em_self_c2, None, None, sample, u, r, k, s, ls, lsw)


@kernel(overloads=(), cache=True, nogil=True)
def _wb_accum_c_stats(
    c_mat,
    em_full,
    em_unc,
    em_self_c2,
    em_c2_c2,
    partner_unmasked_sub,
    apply_partner_mask,
    sample,
    u_sub,
    ls,
    lsw,
    wf,
    eval_all_rows,
    cls_offsets,
    mem_offsets,
    cls_members,
    a_hit,
    s,
    k,
    off,
    c_buf,
    cm_buf,
    do_buf,
    dm_buf,
):
    """Accumulate whole-block cavity carrier mass, C excess, do_wb, and dm_wb for one sub-bin."""
    if eval_all_rows:
        for r in range(k):
            cm_u, do_u, dm_u = _partner_bin_delta(
                c_mat, em_full, em_unc, em_self_c2, em_c2_c2, partner_unmasked_sub, apply_partner_mask, sample, u_sub, r, k, s, ls, lsw
            )
            cm_buf[off, r, a_hit] += wf * cm_u
            do_buf[off, r, a_hit] += do_u
            dm_buf[off, r, a_hit] += dm_u
        return

    c_start = cls_offsets[a_hit]
    c_stop = cls_offsets[a_hit + 1]
    for cls_i in range(c_start, c_stop):
        m0 = mem_offsets[cls_i]
        m1 = mem_offsets[cls_i + 1]
        dc1 = -1.0
        dc2 = -1.0
        dc_arg = -1
        for idx_m in range(m0, m1):
            t = cls_members[idx_m]
            vc = c_mat[t, t]
            if vc > dc1:
                dc2 = dc1
                dc1 = vc
                dc_arg = t
            elif vc > dc2:
                dc2 = vc
        for j in range(s):
            cc1 = -1.0
            cc2 = -1.0
            cc_arg = -1
            for idx_m in range(m0, m1):
                t = cls_members[idx_m]
                vc = c_mat[t, j]
                if vc > cc1:
                    cc2 = cc1
                    cc1 = vc
                    cc_arg = t
                elif vc > cc2:
                    cc2 = vc
            for idx_m in range(m0, m1):
                r = cls_members[idx_m]
                other_c = cc2 if r == cc_arg else cc1
                if j == r:
                    od_c = dc2 if r == dc_arg else dc1
                    if od_c > other_c:
                        other_c = od_c
                    wc = c_mat[r, r]
                    if wc > other_c:
                        c_buf[off, r, a_hit] += wf * (wc - other_c)
                else:
                    wc = c_mat[r, j]
                    if wc > other_c:
                        c_buf[off, r, a_hit] += wf * 2.0 * (wc - other_c)
        for idx_m in range(m0, m1):
            r = cls_members[idx_m]
            _, do_u, dm_u = _partner_bin_delta(
                c_mat, em_full, em_unc, em_self_c2, em_c2_c2, partner_unmasked_sub, apply_partner_mask, sample, u_sub, r, k, s, ls, lsw
            )
            do_buf[off, r, a_hit] += do_u
            dm_buf[off, r, a_hit] += dm_u


@kernel(overloads=(), cache=True, nogil=True)
def _wb_accum_site_flip(
    c_mat,
    h,
    gl,
    obs,
    law,
    background,
    informative,
    partner_unmasked_sub,
    apply_partner_mask,
    pair_term,
    tiny,
    sample,
    u_sub,
    sf0,
    sf1,
    blk_f0,
    a_hit,
    s,
    k,
    cell_site_off,
    row_w_active,
    terms,
    off,
    flip_buf,
):
    """Fused per-site allele-flip opposition accumulation for one sample and sub-bin."""
    any_w = False
    for r in range(k):
        if cell_site_off[r, a_hit] >= 0:
            w_row = c_mat[r, r]
            for j in range(s):
                if j != r:
                    w_row += 2.0 * c_mat[r, j]
            if w_row > 1e-12:
                row_w_active[r] = True
                any_w = True
            else:
                row_w_active[r] = False
        else:
            row_w_active[r] = False
    if not any_w:
        return
    for site in range(sf0, sf1):
        if not obs[sample, site] or not informative[site]:
            continue
        _fill_site_terms(
            gl[sample, site],
            law[sample, site, 0],
            law[sample, site, 1],
            background[site],
            tiny,
            terms,
        )
        site_rel = site - blk_f0
        for r in range(k):
            if not row_w_active[r]:
                continue
            ra = h[r, site]
            if ra < 0:
                continue
            fa = 1 - ra
            acc = 0.0
            w_rr = c_mat[r, r]
            if w_rr > 0.0:
                acc += w_rr * (terms[pair_term[4 * fa + fa]] - terms[pair_term[4 * ra + ra]])
            for j in range(s):
                if j == r:
                    continue
                w_rj = 2.0 * c_mat[r, j]
                if w_rj <= 0.0:
                    continue
                if j == k:
                    jc = 3
                elif (apply_partner_mask and partner_unmasked_sub[j, u_sub]) or h[j, site] < 0:
                    jc = 2
                else:
                    jc = int(h[j, site])
                acc += w_rj * (terms[pair_term[4 * fa + jc]] - terms[pair_term[4 * ra + jc]])
            flip_buf[off, cell_site_off[r, a_hit] + site_rel] += acc


@kernel(overloads=(), cache=True, nogil=True)
def _wb_backward_step_linear(log_em, sample, u, pi, r_val, beta, e_b, row_sum, col_sum, beta_next):
    """One linear-space backward transition step from sub-bin ``u`` to ``u - 1``."""
    s = len(pi)
    m_e = -np.inf
    for i in range(s):
        if pi[i] > 0.0:
            for j in range(s):
                if pi[j] > 0.0:
                    v = log_em[sample, u, i, j]
                    if math.isnan(v) or v == np.inf:
                        return False
                    if v > m_e:
                        m_e = v
    if not math.isfinite(m_e):
        return False
    for i in range(s):
        for j in range(s):
            if pi[i] > 0.0 and pi[j] > 0.0:
                v = log_em[sample, u, i, j]
                ev = 0.0 if v == -np.inf else math.exp(v - m_e)
            else:
                ev = 0.0
            e_b[i, j] = beta[i, j] * ev
    _redraw_backward_into(e_b, pi, r_val, row_sum, col_sum, beta_next)
    tot_b = 0.0
    for i in range(s):
        for j in range(s):
            tot_b += beta_next[i, j]
    if not (tot_b > _MIN_NORMAL and math.isfinite(tot_b)):
        return False
    inv_b = 1.0 / tot_b
    for i in range(s):
        for j in range(s):
            beta[i, j] = beta_next[i, j] * inv_b
    return True


@kernel(overloads=(), cache=True, nogil=True)
def _wb_backward_step_log(log_em, sample, u, pi, log_pi, dist, beta, log_e, log_post):
    """One exact log-space backward transition step from sub-bin ``u`` to ``u - 1``."""
    s = len(pi)
    m_e = -np.inf
    for i in range(s):
        if pi[i] > 0.0:
            for j in range(s):
                if pi[j] > 0.0:
                    v = log_em[sample, u, i, j]
                    if v > m_e:
                        m_e = v
    if math.isfinite(m_e):
        for i in range(s):
            for j in range(s):
                if pi[i] > 0.0 and pi[j] > 0.0:
                    log_e[i, j] = log_em[sample, u, i, j] - m_e
                else:
                    log_e[i, j] = -np.inf
    else:
        for i in range(s):
            for j in range(s):
                log_e[i, j] = 0.0 if (pi[i] > 0.0 and pi[j] > 0.0) else -np.inf
    for i in range(s):
        for j in range(s):
            log_post[i, j] = beta[i, j] + log_e[i, j]
    nxt = _redraw_backward_log(log_post, log_pi, dist)
    lse_b = _lse_2d(nxt)
    if math.isfinite(lse_b):
        for i in range(s):
            for j in range(s):
                beta[i, j] = nxt[i, j] - lse_b
    else:
        for i in range(s):
            for j in range(s):
                beta[i, j] = 0.0


@kernel(
    overloads=(
        "f64[4], f64[4], f64[3], f64[2], f64[2], b[2], b, f64[1]*3, f64, f64, i64[1], i64[1], b[1], i64[2], b, "
        "i8[2], f64[3], b[2], f64[3], i64[1], i64[1], b[2], f64, i64"
    ),
    cache=True, parallel=True, nogil=True,
)
def _wb_cavity_rescue_lanes(
    log_em,
    em_full,
    em_unc,
    em_self_c2,
    em_c2_c2,
    partner_unmasked_sub,
    apply_partner_mask,
    sub_recomb,
    sub_weights,
    intervals_morgans,
    rate,
    background_mass,
    blk_sub_starts,
    blk_sub_stops,
    active_blocks,
    class_id,
    eval_all_rows,
    h,
    gl,
    obs,
    law,
    sub_starts,
    sub_stops,
    eval_flip_mask,
    site_flip_floor,
    lanes,
):
    """Fused exact whole-block cavity kernel (A15-02 + A15-03 + A15-01/A40-10 + A15-12 lane scratch).

    Computes in one streaming forward-backward pass over ``log_em`` (zero third 4D tensor):
      - Exact internal Morgan propagation across ``intervals_morgans[s0 .. s1 - 2]`` inside wide
        sub-binned blocks (``s1 - s0 > 1``), in both linear space and exact log-space fallback.
      - Partner-masked emissions (``em_unc[s, u, r] - em_c2_c2[s, u]`` when ``apply_partner_mask``
        and ``j < k and partner_unmasked_sub[j, u]``).
      - When ``not eval_all_rows`` (rescue mode): strictly-left L, strictly-right R, and site-weighted
        exact whole-block cavity C symmetrized excess carrier masses in O(K * S) top-1/top-2 scans
        plus whole-block ``do_wb`` and ``dm_wb`` across duplicate equivalence classes.
      - When ``eval_all_rows`` (whole-block relapse mode): site-weighted whole-block carrier mass
        ``cm_wb`` plus ``do_wb`` and ``dm_wb`` for all K rows on ``active_blocks`` (zero sub-bin leakage).
      - Fused whole-block site-wise allele-flip opposition ``pos_flip_excess`` over cells where
        ``eval_flip_mask[r, b]`` is True, reduced in strictly ascending sample order for lane-count
        invariance and exact 3-way (REF/ALT, permutation, chromosome-mirror) symmetry.
    """
    n, n_sub, s, _ = log_em.shape
    k = s - 1 if s > 1 else 0
    n_blk = len(blk_sub_starts)
    out_l = np.zeros((k, n_blk), dtype=np.float64)
    out_r = np.zeros((k, n_blk), dtype=np.float64)
    out_c = np.zeros((k, n_blk), dtype=np.float64)
    out_cm = np.zeros((k, n_blk), dtype=np.float64)
    out_do = np.zeros((k, n_blk), dtype=np.float64)
    out_dm = np.zeros((k, n_blk), dtype=np.float64)
    out_pos_flip = np.zeros((k, n_blk), dtype=np.float64)
    if k < 1 or ((not eval_all_rows) and k < 2) or n == 0 or n_sub == 0 or n_blk < 2:
        return out_l, out_r, out_c, out_cm, out_do, out_dm, out_pos_flip

    active_idx = np.empty(n_blk, dtype=np.int64)
    start_sub_to_active = np.full(n_sub, -1, dtype=np.int64)
    end_sub_to_active = np.full(n_sub, -1, dtype=np.int64)
    cls_offsets = np.empty(n_blk + 1, dtype=np.int64)
    mem_offsets = np.empty(n_blk * max(1, k // 2) + 1, dtype=np.int64)
    cls_members = np.empty(n_blk * max(1, k), dtype=np.int64)
    seen_row = np.empty(k, dtype=np.bool_)
    tmp_members = np.empty(k, dtype=np.int64)

    n_active = 0
    n_classes = 0
    n_members = 0
    max_span = 1
    cls_offsets[0] = 0
    mem_offsets[0] = 0
    for b in range(n_blk):
        if not active_blocks[b]:
            continue
        s0 = blk_sub_starts[b]
        s1 = blk_sub_stops[b]
        if s0 < 0 or s1 <= s0 or s1 > n_sub:
            continue
        if eval_all_rows:
            active_idx[n_active] = b
            start_sub_to_active[s0] = n_active
            end_sub_to_active[s1 - 1] = n_active
            if s1 - s0 > max_span:
                max_span = s1 - s0
            n_active += 1
            cls_offsets[n_active] = n_classes
        else:
            for r in range(k):
                seen_row[r] = False
            blk_classes_start = n_classes
            for r in range(k):
                if seen_row[r]:
                    continue
                cid = class_id[r, b]
                if cid < 0:
                    continue
                seen_row[r] = True
                cnt = 1
                tmp_members[0] = r
                for t in range(r + 1, k):
                    if (not seen_row[t]) and class_id[t, b] == cid:
                        seen_row[t] = True
                        tmp_members[cnt] = t
                        cnt += 1
                if cnt >= 2:
                    for idx_m in range(cnt):
                        cls_members[n_members] = tmp_members[idx_m]
                        n_members += 1
                    n_classes += 1
                    mem_offsets[n_classes] = n_members
            if n_classes > blk_classes_start:
                active_idx[n_active] = b
                start_sub_to_active[s0] = n_active
                end_sub_to_active[s1 - 1] = n_active
                if s1 - s0 > max_span:
                    max_span = s1 - s0
                n_active += 1
                cls_offsets[n_active] = n_classes
    if n_active == 0:
        return out_l, out_r, out_c, out_cm, out_do, out_dm, out_pos_flip

    # Compact per-(active_row, active_block) site-flip layout (zero allocation when eval_flip_mask is all False).
    cell_site_off = np.full((k, n_active), -1, dtype=np.int64)
    blk_has_flip = np.zeros(n_active, dtype=np.bool_)
    n_flip_sites_total = 0
    for a_idx in range(n_active):
        b = active_idx[a_idx]
        s0 = blk_sub_starts[b]
        s1 = blk_sub_stops[b]
        blk_len = sub_stops[s1 - 1] - sub_starts[s0]
        if blk_len <= 0:
            continue
        for r in range(k):
            if eval_flip_mask[r, b]:
                blk_has_flip[a_idx] = True
                cell_site_off[r, a_idx] = n_flip_sites_total
                n_flip_sites_total += blk_len

    if n_flip_sites_total > 0:
        length = h.shape[1]
        background = np.zeros(length, dtype=np.float64)
        informative = np.zeros(length, dtype=np.bool_)
        for a_idx in range(n_active):
            if not blk_has_flip[a_idx]:
                continue
            b = active_idx[a_idx]
            f0 = sub_starts[blk_sub_starts[b]]
            f1 = sub_stops[blk_sub_stops[b] - 1]
            for site in range(f0, f1):
                called = 0
                alt = 0
                for i in range(k):
                    if h[i, site] >= 0:
                        called += 1
                        alt += h[i, site]
                background[site] = (1.0 + alt) / (2.0 + called)
                informative[site] = called > 0
        site_flip_acc = np.zeros(n_flip_sites_total, dtype=np.float64)
    else:
        background = np.zeros(1, dtype=np.float64)
        informative = np.zeros(1, dtype=np.bool_)
        site_flip_acc = np.zeros(1, dtype=np.float64)

    pi = np.full(s, (1.0 - background_mass) / (s - 1), dtype=np.float64)
    pi[-1] = background_mass
    pi_outer = np.outer(pi, pi)
    log_pi = np.empty(s, dtype=np.float64)
    min_pos_pi = 1.0
    has_pos_pi = False
    for i in range(s):
        if pi[i] > 0.0:
            log_pi[i] = math.log(pi[i])
            if not has_pos_pi or pi[i] < min_pos_pi:
                min_pos_pi = pi[i]
                has_pos_pi = True
        else:
            log_pi[i] = -np.inf
    if not has_pos_pi:
        min_pos_pi = 0.0
    r_arr = np.empty(max(1, n_sub - 1), dtype=np.float64)
    has_tiny_edge = (not has_pos_pi) or (min_pos_pi < _MIN_EDGE_FLOOR)
    for u in range(1, n_sub):
        du = rate * intervals_morgans[u - 1]
        ru = -math.expm1(-du) if du > 0.0 else 0.0
        r_arr[u - 1] = ru
        if not has_tiny_edge:
            if not (du > 0.0 and ru * min_pos_pi >= _MIN_EDGE_FLOOR):
                has_tiny_edge = True

    log_stay = np.empty(n_sub, dtype=np.float64)
    log_switch = np.empty(n_sub, dtype=np.float64)
    for u in range(n_sub):
        rho = sub_recomb[u]
        log_stay[u] = math.log1p(-rho)
        log_switch[u] = math.log(rho)

    pair_term = np.array(_CODE_PAIR_TERM, dtype=np.int8)
    tiny = TINY_LIKELIHOOD

    active = min(n, max(1, lanes))
    per_lane_pred = 8 * (n_active + 2 * max_span) * s * s
    per_sample_buf = 6 * 8 * k * n_active + 8 * n_flip_sites_total
    if active == 1:
        lane_cap = 1
        chunk = 1
    else:
        scratch_budget = 8 * active * n_sub * s * s
        per_lane_total = per_lane_pred + per_sample_buf
        lane_cap = scratch_budget // per_lane_total if per_lane_total > 0 else active
        if lane_cap < 1:
            lane_cap = 1
        elif lane_cap > active:
            lane_cap = active
        rem_budget = scratch_budget - lane_cap * per_lane_pred
        buf_cap = 8 << 20
        if rem_budget < buf_cap:
            buf_cap = rem_budget
        if per_sample_buf <= 0:
            target_chunk = n
        elif buf_cap <= 0:
            target_chunk = 1
        else:
            target_chunk = buf_cap // per_sample_buf
        if target_chunk > 64:
            target_chunk = 64
        if target_chunk < 1:
            target_chunk = 1
        chunk = lane_cap if (target_chunk < lane_cap and lane_cap * per_sample_buf <= (8 << 20)) else target_chunk
        if chunk > n:
            chunk = n
        if lane_cap > chunk:
            lane_cap = chunk

    predicted_all = np.empty((lane_cap, n_active, s, s), dtype=np.float64)
    l_buf = np.empty((chunk, k, n_active), dtype=np.float64)
    r_buf = np.empty((chunk, k, n_active), dtype=np.float64)
    c_buf = np.empty((chunk, k, n_active), dtype=np.float64)
    cm_buf = np.empty((chunk, k, n_active), dtype=np.float64)
    do_buf = np.empty((chunk, k, n_active), dtype=np.float64)
    dm_buf = np.empty((chunk, k, n_active), dtype=np.float64)
    flip_buf = np.empty((chunk, n_flip_sites_total), dtype=np.float64) if n_flip_sites_total > 0 else np.empty((1, 1), dtype=np.float64)

    for base in range(0, n, chunk):
        stop = base + chunk
        if stop > n:
            stop = n
        count = stop - base
        lane_count = count if count < lane_cap else lane_cap
        for lane in prange(lane_count):
            predicted = predicted_all[lane]
            fwd_sub = np.empty((max_span, s, s), dtype=np.float64)
            bwd_sub = np.empty((max_span, s, s), dtype=np.float64)
            x = np.empty((s, s), dtype=np.float64)
            x_next = np.empty((s, s), dtype=np.float64)
            beta = np.empty((s, s), dtype=np.float64)
            beta_next = np.empty((s, s), dtype=np.float64)
            e_b = np.empty((s, s), dtype=np.float64)
            l_mat = np.empty((s, s), dtype=np.float64)
            r_mat = np.empty((s, s), dtype=np.float64)
            c_mat = np.empty((s, s), dtype=np.float64)
            log_e = np.empty((s, s), dtype=np.float64)
            log_post = np.empty((s, s), dtype=np.float64)
            row_sum = np.empty(s, dtype=np.float64)
            col_sum = np.empty(s, dtype=np.float64)
            terms = np.empty(_EMISSION_TERMS, dtype=np.float64)
            row_w_active = np.empty(k, dtype=np.bool_)
            for off in range(lane, count, lane_count):
                sample = base + off
                ok = (not has_tiny_edge) and _wb_forward_linear_sample(
                    log_em, sample, pi, pi_outer, r_arr, start_sub_to_active, predicted, x, x_next, row_sum, col_sum
                )

                for pass_mode in range(2):
                    if pass_mode == 0 and not ok:
                        continue
                    if pass_mode == 1 and ok:
                        break
                    for a_i in range(n_active):
                        for r in range(k):
                            l_buf[off, r, a_i] = 0.0
                            r_buf[off, r, a_i] = 0.0
                            c_buf[off, r, a_i] = 0.0
                            cm_buf[off, r, a_i] = 0.0
                            do_buf[off, r, a_i] = 0.0
                            dm_buf[off, r, a_i] = 0.0
                    if n_flip_sites_total > 0:
                        for idx_f in range(n_flip_sites_total):
                            flip_buf[off, idx_f] = 0.0

                    is_lin = pass_mode == 0
                    if is_lin:
                        for i in range(s):
                            for j in range(s):
                                beta[i, j] = 1.0
                    else:
                        _wb_forward_log_sample(
                            log_em, sample, pi, log_pi, intervals_morgans, rate, start_sub_to_active, predicted, x, log_e
                        )
                        for i in range(s):
                            for j in range(s):
                                beta[i, j] = 0.0

                    for u in range(n_sub - 1, -1, -1):
                        a_hit = end_sub_to_active[u]
                        if a_hit >= 0:
                            b_hit = active_idx[a_hit]
                            s0 = blk_sub_starts[b_hit]
                            s1 = blk_sub_stops[b_hit]
                            span = s1 - s0
                            for i in range(s):
                                for j in range(s):
                                    fwd_sub[0, i, j] = predicted[a_hit, i, j]
                                    bwd_sub[span - 1, i, j] = beta[i, j]
                            if is_lin:
                                for m_i in range(1, span):
                                    _redraw_forward_into(
                                        fwd_sub[m_i - 1], pi, r_arr[s0 + m_i - 1], row_sum, col_sum, fwd_sub[m_i]
                                    )
                                for m_i in range(span - 2, -1, -1):
                                    _redraw_backward_into(
                                        bwd_sub[m_i + 1], pi, r_arr[s0 + m_i], row_sum, col_sum, bwd_sub[m_i]
                                    )
                                    tb = 0.0
                                    for i in range(s):
                                        for j in range(s):
                                            tb += bwd_sub[m_i, i, j]
                                    if not (tb > _MIN_NORMAL and math.isfinite(tb)):
                                        ok = False
                                        break
                                    inv_tb = 1.0 / tb
                                    for i in range(s):
                                        for j in range(s):
                                            bwd_sub[m_i, i, j] *= inv_tb
                                if not ok:
                                    break
                            else:
                                for m_i in range(1, span):
                                    fwd_sub[m_i] = _redraw_forward_log(
                                        fwd_sub[m_i - 1], log_pi, rate * intervals_morgans[s0 + m_i - 1]
                                    )
                                for m_i in range(span - 2, -1, -1):
                                    cur_b = _redraw_backward_log(
                                        bwd_sub[m_i + 1], log_pi, rate * intervals_morgans[s0 + m_i]
                                    )
                                    lb = _lse_2d(cur_b)
                                    if math.isfinite(lb):
                                        for i in range(s):
                                            for j in range(s):
                                                bwd_sub[m_i, i, j] = cur_b[i, j] - lb
                                    else:
                                        for i in range(s):
                                            for j in range(s):
                                                bwd_sub[m_i, i, j] = 0.0

                            if not eval_all_rows:
                                if is_lin:
                                    tot_l = 0.0
                                    tot_r = 0.0
                                    for i in range(s):
                                        for j in range(s):
                                            lv = fwd_sub[0, i, j]
                                            rv = bwd_sub[span - 1, i, j] * pi_outer[i, j]
                                            l_mat[i, j] = lv
                                            r_mat[i, j] = rv
                                            tot_l += lv
                                            tot_r += rv
                                    if not (
                                        tot_l > _MIN_NORMAL
                                        and math.isfinite(tot_l)
                                        and tot_r > _MIN_NORMAL
                                        and math.isfinite(tot_r)
                                    ):
                                        ok = False
                                        break
                                    inv_l = 1.0 / tot_l
                                    inv_r = 1.0 / tot_r
                                    for i in range(s):
                                        for j in range(s):
                                            l_mat[i, j] *= inv_l
                                            r_mat[i, j] *= inv_r
                                else:
                                    for i in range(s):
                                        for j in range(s):
                                            l_mat[i, j] = fwd_sub[0, i, j]
                                            r_mat[i, j] = bwd_sub[span - 1, i, j] + (log_pi[i] + log_pi[j])
                                    lse_l = _lse_2d(l_mat)
                                    lse_r = _lse_2d(r_mat)
                                    for i in range(s):
                                        for j in range(s):
                                            l_mat[i, j] = (
                                                math.exp(l_mat[i, j] - lse_l) if math.isfinite(lse_l) else pi_outer[i, j]
                                            )
                                            r_mat[i, j] = (
                                                math.exp(r_mat[i, j] - lse_r) if math.isfinite(lse_r) else pi_outer[i, j]
                                            )
                                for i in range(s):
                                    for j in range(i + 1, s):
                                        ml = 0.5 * (l_mat[i, j] + l_mat[j, i])
                                        l_mat[i, j] = ml
                                        l_mat[j, i] = ml
                                        mr = 0.5 * (r_mat[i, j] + r_mat[j, i])
                                        r_mat[i, j] = mr
                                        r_mat[j, i] = mr
                                _wb_accum_lr_excess(
                                    l_mat, r_mat, cls_offsets, mem_offsets, cls_members, a_hit, s, off, l_buf, r_buf
                                )

                            w_tot = 0.0
                            for m_i in range(span):
                                w_tot += sub_weights[s0 + m_i]
                            if w_tot <= 0.0:
                                w_tot = 1.0
                            blk_f0 = sub_starts[s0] if blk_has_flip[a_hit] else 0

                            for m_i in range(span):
                                u_sub = s0 + m_i
                                wf = sub_weights[u_sub] / w_tot
                                if is_lin:
                                    tot_c = 0.0
                                    for i in range(s):
                                        for j in range(s):
                                            cv = fwd_sub[m_i, i, j] * bwd_sub[m_i, i, j]
                                            c_mat[i, j] = cv
                                            tot_c += cv
                                    if not (tot_c > _MIN_NORMAL and math.isfinite(tot_c)):
                                        ok = False
                                        break
                                    inv_c = 1.0 / tot_c
                                    for i in range(s):
                                        for j in range(s):
                                            c_mat[i, j] *= inv_c
                                else:
                                    for i in range(s):
                                        for j in range(s):
                                            c_mat[i, j] = fwd_sub[m_i, i, j] + bwd_sub[m_i, i, j]
                                    lse_c = _lse_2d(c_mat)
                                    for i in range(s):
                                        for j in range(s):
                                            c_mat[i, j] = (
                                                math.exp(c_mat[i, j] - lse_c) if math.isfinite(lse_c) else pi_outer[i, j]
                                            )
                                for i in range(s):
                                    for j in range(i + 1, s):
                                        mc = 0.5 * (c_mat[i, j] + c_mat[j, i])
                                        c_mat[i, j] = mc
                                        c_mat[j, i] = mc

                                _wb_accum_c_stats(
                                    c_mat,
                                    em_full,
                                    em_unc,
                                    em_self_c2,
                                    em_c2_c2,
                                    partner_unmasked_sub,
                                    apply_partner_mask,
                                    sample,
                                    u_sub,
                                    log_stay[u_sub],
                                    log_switch[u_sub],
                                    wf,
                                    eval_all_rows,
                                    cls_offsets,
                                    mem_offsets,
                                    cls_members,
                                    a_hit,
                                    s,
                                    k,
                                    off,
                                    c_buf,
                                    cm_buf,
                                    do_buf,
                                    dm_buf,
                                )

                                if blk_has_flip[a_hit]:
                                    _wb_accum_site_flip(
                                        c_mat,
                                        h,
                                        gl,
                                        obs,
                                        law,
                                        background,
                                        informative,
                                        partner_unmasked_sub,
                                        apply_partner_mask,
                                        pair_term,
                                        tiny,
                                        sample,
                                        u_sub,
                                        sub_starts[u_sub],
                                        sub_stops[u_sub],
                                        blk_f0,
                                        a_hit,
                                        s,
                                        k,
                                        cell_site_off,
                                        row_w_active,
                                        terms,
                                        off,
                                        flip_buf,
                                    )
                            if is_lin and not ok:
                                break

                        if u:
                            if is_lin:
                                if not _wb_backward_step_linear(
                                    log_em, sample, u, pi, r_arr[u - 1], beta, e_b, row_sum, col_sum, beta_next
                                ):
                                    ok = False
                                    break
                            else:
                                _wb_backward_step_log(
                                    log_em, sample, u, pi, log_pi, rate * intervals_morgans[u - 1], beta, log_e, log_post
                                )

        # Strictly ascending sample reduction across the chunk for exact lane-count invariance.
        for off in range(count):
            for a_idx in range(n_active):
                b = active_idx[a_idx]
                for r in range(k):
                    out_l[r, b] += l_buf[off, r, a_idx]
                    out_r[r, b] += r_buf[off, r, a_idx]
                    out_c[r, b] += c_buf[off, r, a_idx]
                    out_cm[r, b] += cm_buf[off, r, a_idx]
                    out_do[r, b] += do_buf[off, r, a_idx]
                    out_dm[r, b] += dm_buf[off, r, a_idx]
            if n_flip_sites_total > 0:
                for idx_f in range(n_flip_sites_total):
                    site_flip_acc[idx_f] += flip_buf[off, idx_f]

    if n_flip_sites_total > 0:
        for a_idx in range(n_active):
            if not blk_has_flip[a_idx]:
                continue
            b = active_idx[a_idx]
            blk_len = sub_stops[blk_sub_stops[b] - 1] - sub_starts[blk_sub_starts[b]]
            for r in range(k):
                off0 = cell_site_off[r, a_idx]
                if off0 < 0:
                    continue
                p_exc = 0.0
                for off_s in range(blk_len):
                    v = site_flip_acc[off0 + off_s]
                    if v > site_flip_floor:
                        p_exc += v - site_flip_floor
                out_pos_flip[r, b] = p_exc

    return out_l, out_r, out_c, out_cm, out_do, out_dm, out_pos_flip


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
    n, n_sub, s, _ = log_em.shape
    k = max(0, s - 1)
    n_blk = len(blk_sub_starts)
    apply_pm = em_c2_c2 is not None and partner_unmasked_sub is not None
    c2_arr = _require_cw(em_c2_c2, np.float64) if apply_pm else np.zeros((n, n_sub), dtype=np.float64)
    pm_arr = _require_cw(partner_unmasked_sub, np.bool_) if apply_pm else np.zeros((k, n_sub), dtype=np.bool_)
    w_arr = _require_cw(sub_weights, np.float64) if sub_weights is not None else np.ones(n_sub, dtype=np.float64)
    has_flip = eval_flip_mask is not None and h_inf is not None and gl is not None and observed is not None and law is not None
    h_arr = _require_cw(h_inf, np.int8) if has_flip else np.zeros((k, 0), dtype=np.int8)
    gl_arr = _require_cw(gl, np.float64) if has_flip else np.zeros((n, 0, 3), dtype=np.float64)
    obs_arr = _require_cw(observed, np.bool_) if has_flip else np.zeros((n, 0), dtype=np.bool_)
    law_arr = _require_cw(law, np.float64) if has_flip else np.zeros((n, 0, 2), dtype=np.float64)
    ss_arr = _require_cw(sub_starts, np.int64) if (has_flip and sub_starts is not None) else np.zeros(n_sub, dtype=np.int64)
    se_arr = _require_cw(sub_stops, np.int64) if (has_flip and sub_stops is not None) else np.zeros(n_sub, dtype=np.int64)
    fm_arr = _require_cw(eval_flip_mask, np.bool_) if has_flip else np.zeros((k, n_blk), dtype=np.bool_)
    lanes = min(int(n), max(1, int(get_num_threads())))
    out_l, out_r, out_c, _out_cm, out_do, out_dm, out_pos_flip = _wb_cavity_rescue_lanes(
        log_em,
        em_full,
        em_unc,
        em_self_c2,
        c2_arr,
        pm_arr,
        bool(apply_pm),
        _require_cw(sub_recomb, np.float64),
        w_arr,
        _require_cw(intervals_morgans, np.float64),
        float(rate),
        float(background_mass),
        _require_cw(blk_sub_starts, np.int64),
        _require_cw(blk_sub_stops, np.int64),
        _require_cw(active_blocks, np.bool_),
        _require_cw(class_id, np.int64),
        False,
        h_arr,
        gl_arr,
        obs_arr,
        law_arr,
        ss_arr,
        se_arr,
        fm_arr,
        float(site_flip_floor),
        lanes,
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
    n, _, s, _ = log_em.shape
    k = max(0, s - 1)
    n_blk = len(blk_sub_starts)
    dummy_cid = np.full((k, n_blk), -1, dtype=np.int64)
    lanes = min(int(n), max(1, int(get_num_threads())))
    _l, _r, _c, out_cm, out_do, out_dm, out_pos_flip = _wb_cavity_rescue_lanes(
        log_em,
        em_full,
        em_unc,
        em_self_c2,
        _require_cw(em_c2_c2, np.float64),
        _require_cw(partner_unmasked_sub, np.bool_),
        True,
        _require_cw(sub_recomb, np.float64),
        _require_cw(sub_weights, np.float64),
        _require_cw(intervals_morgans, np.float64),
        float(rate),
        float(background_mass),
        _require_cw(blk_sub_starts, np.int64),
        _require_cw(blk_sub_stops, np.int64),
        _require_cw(active_blocks, np.bool_),
        dummy_cid,
        True,
        _require_cw(h_inf, np.int8),
        _require_cw(gl, np.float64),
        _require_cw(observed, np.bool_),
        _require_cw(law, np.float64),
        _require_cw(sub_starts, np.int64),
        _require_cw(sub_stops, np.int64),
        _require_cw(eval_flip_mask, np.bool_),
        float(site_flip_floor),
        lanes,
    )
    return out_cm, out_do, out_dm, out_pos_flip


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

        # A15-03 Pass-0 rule: mask unmasked partners via em_c2_c2 ONLY for it >= 1 (once genuine unmasks
        # remain rather than the Pass-0 simultaneous mask of every duplicate owner).
        use_pm = it >= 1
        claim_threads()
        cm_sub, do_sub, dm_sub = _cavity_block_stats(
            cav,
            em_full,
            em_unc,
            em_self_c2,
            sub_recomb,
            em_c2_c2=em_c2_c2 if use_pm else None,
            partner_unmasked_sub=unm_sub if use_pm else None,
        )
        stats_partner_masked = use_pm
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

    # Post-convergence whole-block two-sided symmetrized excess-mass rescue (V3b_STRICT_HURT_BH)
    # with exact internal Morgan propagation (A15-02), partner code=2 masking (A15-03), fused
    # site-flip opposition, strict garbage-collector guard on hurt_base cells, and monotone
    # whole-block relapse verification iterated to convergence.
    u_base = unmasked
    cand_rescue = u_base & dup
    if max_iters > 0 and np.any(cand_rescue):
        base_key = u_base.tobytes()
        u_base_sub = u_base if is_identity else np.ascontiguousarray(u_base[:, sub_to_block], dtype=np.bool_)
        if cav_mask_key != base_key:
            claim_threads()
            _fill_masked_emissions(h_inf, u_base_sub, em_full, gl, observed, law, sub_starts, sub_stops, cav)
            claim_threads()
            slots_sub = _carrier_weights(cav, sub_intervals, float(rate), float(unknown_mass), count_band)
            cav_mask_key = base_key
            stats_partner_masked = False
        if not stats_partner_masked:
            claim_threads()
            cm_sub, do_sub, dm_sub = _cavity_block_stats(
                cav,
                em_full,
                em_unc,
                em_self_c2,
                sub_recomb,
                em_c2_c2=em_c2_c2,
                partner_unmasked_sub=u_base_sub,
            )
            stats_partner_masked = True
            if is_identity:
                car_mass, delta_own, delta_mix = cm_sub, do_sub, dm_sub
            else:
                car_mass, delta_own, delta_mix = _aggregate_subbin_stats(
                    cm_sub, do_sub, dm_sub, sub_starts, sub_stops, blk_sub_starts, blk_sub_stops
                )
        cm_b = car_mass
        hurt_b = (delta_own < unmask_threshold) & (delta_mix < 0.0)

        active_blocks = np.ascontiguousarray(np.any(cand_rescue, axis=0), dtype=np.bool_)
        trial = u_base & (~dup)
        class_id = _allele_class_ids(h_inf, starts, stops, active_blocks, active_rows=~trial)
        if np.any(class_id >= 0):
            trial_sub = trial if is_identity else np.ascontiguousarray(trial[:, sub_to_block], dtype=np.bool_)
            if np.any(trial):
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
                max_cid = int(col.max())
                for cid_val in range(max_cid + 1):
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
                while True:
                    still_res = rescued & (~u_cur)
                    if not np.any(still_res):
                        break
                    key_v = u_cur.tobytes()
                    unm_sub = u_cur if is_identity else np.ascontiguousarray(u_cur[:, sub_to_block], dtype=np.bool_)
                    claim_threads()
                    _fill_masked_emissions(h_inf, unm_sub, em_full, gl, observed, law, sub_starts, sub_stops, cav)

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

                    claim_threads()
                    slots_sub = _carrier_weights(cav, sub_intervals, float(rate), float(unknown_mass), count_band)
                    cav_mask_key = key_v
                    converged_iters += 1

                    claim_threads()
                    cm_sub, do_sub, dm_sub = _cavity_block_stats(
                        cav,
                        em_full,
                        em_unc,
                        em_self_c2,
                        sub_recomb,
                        em_c2_c2=em_c2_c2,
                        partner_unmasked_sub=unm_sub,
                    )
                    stats_partner_masked = True
                    if is_identity:
                        car_mass, delta_own, delta_mix = cm_sub, do_sub, dm_sub
                    else:
                        car_mass, delta_own, delta_mix = _aggregate_subbin_stats(
                            cm_sub, do_sub, dm_sub, sub_starts, sub_stops, blk_sub_starts, blk_sub_stops
                        )

                    if not is_identity:
                        wide_res = act_res & ((blk_sub_stops - blk_sub_starts) > 1)
                        if np.any(wide_res):
                            cm_chk = car_mass.copy()
                            do_chk = delta_own.copy()
                            dm_chk = delta_mix.copy()
                            cm_chk[:, wide_res] = cm_w[:, wide_res]
                            do_chk[:, wide_res] = do_w[:, wide_res]
                            dm_chk[:, wide_res] = dm_w[:, wide_res]
                        else:
                            cm_chk, do_chk, dm_chk = car_mass, delta_own, delta_mix
                    else:
                        cm_chk, do_chk, dm_chk = car_mass, delta_own, delta_mix

                    est_v = np.any((~u_cur) & (cm_chk >= established_floor), axis=1)
                    hurt_v = (do_chk < unmask_threshold) & (dm_chk < 0.0)
                    flip_v = pos_flip_v > flip_threshold
                    relapse = still_res & est_v[:, None] & (hurt_v | (cm_chk < zero_mass_cap) | flip_v)
                    if not np.any(relapse):
                        break
                    u_cur = u_cur | relapse
                unmasked = u_cur

    # Recompute final cavity stats whenever the loop exited before evaluating the returned mask
    # (cycle break, max_iterations, relapse emptying rescued, or rescue trial overwriting cav),
    # keeping delta_own/car_mass consistent regardless of return_cavity.
    final_key = unmasked.tobytes()
    if cav_mask_key != final_key:
        unm_sub = unmasked if is_identity else np.ascontiguousarray(unmasked[:, sub_to_block], dtype=np.bool_)
        claim_threads()
        _fill_masked_emissions(h_inf, unm_sub, em_full, gl, observed, law, sub_starts, sub_stops, cav)
        claim_threads()
        slots_sub = _carrier_weights(cav, sub_intervals, float(rate), float(unknown_mass), count_band)
        claim_threads()
        cm_sub, do_sub, dm_sub = _cavity_block_stats(
            cav,
            em_full,
            em_unc,
            em_self_c2,
            sub_recomb,
            em_c2_c2=em_c2_c2,
            partner_unmasked_sub=unm_sub,
        )
        if is_identity:
            car_mass, delta_own = cm_sub, do_sub
        else:
            car_mass, delta_own, _delta_mix = _aggregate_subbin_stats(
                cm_sub, do_sub, dm_sub, sub_starts, sub_stops, blk_sub_starts, blk_sub_stops
            )
    elif (not stats_partner_masked) and np.any(unmasked):
        unm_sub = unmasked if is_identity else np.ascontiguousarray(unmasked[:, sub_to_block], dtype=np.bool_)
        claim_threads()
        cm_sub, do_sub, dm_sub = _cavity_block_stats(
            cav,
            em_full,
            em_unc,
            em_self_c2,
            sub_recomb,
            em_c2_c2=em_c2_c2,
            partner_unmasked_sub=unm_sub,
        )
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
    w_r = (
        cav_sub[:, :, :k, :].sum(axis=3)
        + cav_sub[:, :, :, :k].sum(axis=2)
        - np.diagonal(cav_sub, axis1=2, axis2=3)[:, :, :k]
    )
    for u in range(m_sub):
        for r in active_rows:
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
            p_max = float(np.max(w_rj_s))
            tied = np.flatnonzero(w_rj_s == p_max)
            if len(tied) == 0:
                continue
            if any(int(p) >= k or (int(p) != int(r) and bool(unmasked_blk[int(p)])) for p in tied):
                continue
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
