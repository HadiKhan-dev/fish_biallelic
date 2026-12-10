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
  4. On converged unmasked blocks only: wipe chimeric duplicate alleles to -1, compute exact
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
    _carrier_weights,
    _cavity_block_stats,
    _copy_blocks,
    _emission_grid_blocks,
    _emission_grid_with_code2,
    block_recombination_probability,
)
from .parameters import TINY_LIKELIHOOD, SitePosteriorParameters
from .site_posterior import INFO_MULTIMODAL, guard_withholds, site_release_marginals

__all__ = [
    "UnmaskResult",
    "GapRefitResult",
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


@dataclass(frozen=True)
class GapRefitResult:
    """Output of cavity-zipper unmasking + single-carrier non-dropout refit for one component."""

    unmasked: np.ndarray
    nondrop_passed: np.ndarray
    nondrop_llr: np.ndarray
    delta_own: np.ndarray
    carrier_mass: np.ndarray
    calls: np.ndarray
    posterior_alt: np.ndarray
    called_counts: np.ndarray
    iterations: int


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
) -> UnmaskResult:
    """Run iterative cavity-zipper unmasking on one assembled component.

    Memory stays strictly O(N * B * (K+1)^2) using at most two 4D arrays (``em_full`` and ``cav``).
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
        )

    gl = np.ascontiguousarray(gl, dtype=np.float64)
    observed = np.ascontiguousarray(observed, dtype=np.bool_)
    law = np.ascontiguousarray(cohort_law(cohort, gl.shape[:2]), dtype=np.float64)

    claim_threads()
    em_full, em_unc, em_self_c2 = _emission_grid_with_code2(h_inf, gl, observed, law, starts, stops)
    cav = np.empty_like(em_full)

    unmasked = np.ascontiguousarray(mult >= 2, dtype=np.bool_)
    seen_masks: set[bytes] = set()
    converged_iters = 0
    delta_own = np.zeros((k, bins), dtype=np.float64)
    car_mass = np.zeros((k, bins), dtype=np.float64)
    slots: np.ndarray | None = None
    cav_mask_key: bytes | None = None

    unmask_threshold = -float(parameters.unmask_log_odds)
    established_floor = float(parameters.established_carriers)
    zero_mass_cap = float(parameters.zero_carrier_mass)
    count_band = float(parameters.background_count_band)
    max_iters = max(1, int(parameters.max_iterations))
    dup = mult >= 2
    block_recomb = block_recombination_probability(intervals_morgans, float(rate), bins)

    for it in range(max_iters):
        key = unmasked.tobytes()
        if key in seen_masks:
            break
        seen_masks.add(key)
        converged_iters = it + 1

        claim_threads()
        _fill_masked_emissions(h_inf, unmasked, em_full, gl, observed, law, starts, stops, cav)
        claim_threads()
        slots = _carrier_weights(cav, intervals_morgans, float(rate), float(unknown_mass), count_band)
        cav_mask_key = key

        claim_threads()
        car_mass, delta_own, delta_mix = _cavity_block_stats(cav, em_full, em_unc, em_self_c2, block_recomb)

        established = np.any((~unmasked) & (car_mass >= established_floor), axis=1)
        cand = dup | unmasked
        cand[:, 1:] |= unmasked[:, :-1]
        cand[:, :-1] |= unmasked[:, 1:]
        hurt = (delta_own < unmask_threshold) & (delta_mix < 0.0)
        new_unmasked = cand & established[:, None] & (hurt | (dup & (car_mass < zero_mass_cap)))
        if np.array_equal(new_unmasked, unmasked):
            break
        unmasked = new_unmasked

    # Recompute final cavity stats whenever the loop exited before evaluating the returned mask
    # (cycle break or max_iterations), keeping delta_own/car_mass consistent regardless of return_cavity.
    final_key = unmasked.tobytes()
    if cav_mask_key != final_key:
        claim_threads()
        _fill_masked_emissions(h_inf, unmasked, em_full, gl, observed, law, starts, stops, cav)
        claim_threads()
        slots = _carrier_weights(cav, intervals_morgans, float(rate), float(unknown_mass), count_band)
        claim_threads()
        car_mass, delta_own, _delta_mix = _cavity_block_stats(cav, em_full, em_unc, em_self_c2, block_recomb)

    if not return_cavity:
        return UnmaskResult(unmasked, delta_own, car_mass, None, None, converged_iters)

    return UnmaskResult(unmasked, delta_own, car_mass, cav, slots, converged_iters)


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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the 1-carrier dominance and non-dropout gates for unmasked (and optional intact) rows.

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

    intact_mask = np.zeros(k, dtype=np.bool_) if intact_blk is None else (np.asarray(intact_blk, dtype=np.bool_) & (~unmasked_blk))
    active_rows = np.flatnonzero(unmasked_blk | intact_mask)
    if len(active_rows) == 0:
        return calls, passed, nd_llrs, called_counts

    # Per-sample marginal carrier weight w_r[n, r] = sum_j cav_b[n, r, j] + sum_i cav_b[n, i, r] - cav_b[n, r, r].
    w_r = cav_b[:, :k, :].sum(axis=2) + cav_b[:, :, :k].sum(axis=1) - np.diagonal(cav_b, axis1=1, axis2=2)[:, :k]

    for r in active_rows:
        is_intact = bool(intact_mask[r])
        w_s = w_r[:, r]
        w_top = float(np.max(w_s))
        tot_m = float(w_s.sum())
        if tot_m < min_m or tot_m > max_m or w_top < top_w:
            continue
        top_samples = np.flatnonzero(w_s == w_top)
        if len(top_samples) != 1:
            continue
        s_top = int(top_samples[0])
        w_rj_s = cav_b[s_top, r, :] + cav_b[s_top, :, r]
        w_rj_s[r] = cav_b[s_top, r, r]
        # Score every partner tied for the maximum flanking cavity weight and take the conservative
        # minimum non-dropout LLR so exact partner ties stay strictly row-permutation invariant and
        # 0/1 REF/ALT swap equivariant.
        p_max = float(np.max(w_rj_s))
        tied_partners = np.flatnonzero(w_rj_s == p_max)
        if len(tied_partners) == 0:
            nd_llr = 0.0
        else:
            nd_llr = float("inf")
            for p_raw in tied_partners:
                p = int(p_raw)
                if p >= k or (p != r and unmasked_blk[p]):
                    p_llr = 0.0
                elif is_intact:
                    if p != r:
                        # Intersect the partner's assembly row with its current refit posterior so a
                        # stale error in h_inf_blk[p] cannot masquerade as HET_over_HOM evidence.
                        p_alt = (h_inf_blk[p] == 1) & (q_blk[p] >= nd_p)
                        p_ref = (h_inf_blk[p] == 0) & ((1.0 - q_blk[p]) >= nd_p)
                        p_row = np.where(p_alt, 1, np.where(p_ref, 0, -1)).astype(np.int8)
                        p_llr = non_dropout_llr(
                            gl_blk[s_top], obs_blk[s_top], q_blk[r], multi_blk, p_row, p_row, nd_p
                        )
                    else:
                        p_llr = _hom_over_het_llr(gl_blk[s_top], obs_blk[s_top], multi_blk)
                else:
                    p_row = h_inf_blk[p] if p != r else None
                    p_llr = non_dropout_llr(
                        gl_blk[s_top], obs_blk[s_top], q_blk[r], multi_blk, h_inf_blk[r], p_row, nd_p
                    )
                if p_llr < nd_llr:
                    nd_llr = p_llr
        nd_llrs[r] = nd_llr
        if nd_llr <= nd_min:
            continue
        passed[r] = True
        count = 0
        for off in range(length):
            if multi_blk[off]:
                continue
            qi = float(q_blk[r, off])
            if qi >= thr or (1.0 - qi) >= thr:
                if not guard_withholds(qi, float(shell_blk[r, off]), thr, settings):
                    calls[r, off] = 1 if qi >= thr else 0
                    count += 1
        called_counts[r] = count

    return calls, passed, nd_llrs, called_counts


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
) -> GapRefitResult:
    """Run cavity-zipper unmasking + 1-carrier non-dropout refit on one assembled component.

    Unmasked cells wipe ``h_rel`` to -1 and release 1-carrier calls only where single-carrier
    dominance and strictly positive non-dropout LLR hold. Non-unmasked cells retain ``h_rel``
    unchanged. Strictly 0/1 REF/ALT swap equivariant and row-order invariant.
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

    gl_work = np.ascontiguousarray(gl, dtype=np.float64)
    obs_work = np.ascontiguousarray(observed, dtype=np.bool_)
    law_work = np.ascontiguousarray(cohort_law(cohort, gl_work.shape[:2]), dtype=np.float64)
    h_inf_work = h_inf
    h_rel_work = h_rel

    if search_alleles_reversed:
        gl_work = np.ascontiguousarray(gl_work[..., ::-1])
        law_work = np.ascontiguousarray(law_work[..., ::-1])
        h_inf_work = np.ascontiguousarray(complement_calls(h_inf))
        h_rel_work = np.ascontiguousarray(complement_calls(h_rel))

    gl_work = gl_work.copy()
    gl_work[~obs_work] = 1.0 / 3.0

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
    )

    calls = h_rel_work.copy()
    posterior_alt = np.full((k, length), 0.5, dtype=np.float64)
    nondrop_passed = np.zeros((k, bins), dtype=np.bool_)
    nondrop_llrs = np.zeros((k, bins), dtype=np.float64)
    called_counts = np.zeros((k, bins), dtype=np.int64)

    if np.any(unmask.unmasked):
        assert unmask.cavity is not None
        settings = SitePosteriorParameters().vector(reverse)
        for b in np.flatnonzero(np.any(unmask.unmasked, axis=0)):
            lo, hi = int(starts[b]), int(stops[b])
            cav_b = np.ascontiguousarray(unmask.cavity[:, b], dtype=np.float64)
            claim_threads()
            q_blk, shell_blk, multi_blk = _refit_block_sites(
                gl_work, obs_work, cav_b, law_work, lo, hi, settings
            )
            unm_blk = unmask.unmasked[:, b]
            blk_calls, blk_passed, blk_nd, blk_cnt = single_carrier_block_calls(
                h_inf_work[:, lo:hi],
                unm_blk,
                gl_work[:, lo:hi],
                obs_work[:, lo:hi],
                cav_b,
                q_blk,
                shell_blk,
                multi_blk,
                settings,
                parameters,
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
