"""Refit assembled context founders into evidence-based proposals for covered blocks.

Owns LS26-LS31: complete-coverage tasks, ordered-pair cavity HMM, founder-site
posterior, witness masks and duplicate local-row aggregation. Must not assemble,
schedule workers, read storage or inspect process state.
Method: docs/methods/selection.md#ls26.
Distinct inference rows retain consensus released templates. Local duplicates
sum support and use its weighted posterior, with a plain mean at zero support.
Background count is the minimum label among individual pairs within
BACKGROUND_COUNT_BAND of the pair maximum; pair weights are never aggregated by
label. Interval Morgans are formed once before the redraw expm1 transition.
The component streams cavity emissions and weights in sample chunks bounded by 256 MiB
(matching ``gap_refit._CAVITY_GRID_BUDGET_BYTES``) whenever ``8 * N * B_sub * S^2`` exceeds
the budget, avoiding materializing the full N x B_sub x S x S workspace.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numba import prange

from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.panels import ComponentPanel, LocalPanel
from ...contracts.roles import freeze_record_arrays, record_field
from ...contracts.selection import ContextProposal
from ...core.kernels import kernel
from ...core.positions import insertion_indices
from ...core.ties import census, census_enabled
from ..assembly.api import (
    INFO_FIELDS,
    INFO_MULTIMODAL,
    SETTING_HALF_BAND,
    GapRefitParameters,
    SitePosteriorParameters,
    build_cavity_subbins,
    cavity_carrier_weights as _carrier_weights,
    cavity_emission_grid as _emission_grid,
    cavity_workspace_bytes,
    cavity_zipper_unmask,
    dominant_single_carrier_subbin as _dominant_single_carrier_subbin,
    endpoint_midpoint_intervals,
    guard_withholds,
    local_row_multiplicity,
    single_carrier_block_calls,
    site_release_marginals,
    summarize_sites,
)
from ..shared.alleles import complement_calls
from ..shared.misfit import cohort_law
from .diagnostics import CensusSink
from .fit import unique_rows
from .parameters import BACKGROUND_COUNT_BAND, HALF_CENSUS_WINDOW, ContextRefitParameters, SelectionParameters

__all__ = [
    "refit_task_bytes",
    "refit_component",
    "ContextRefitTask",
    "finish_component",
    "refit_tasks",
    "RefitReport",
    "RefitOutputs",
    "RefitFinished",
]

RefitReport = dict[str, int | float | dict[int, int] | list[tuple[int, int]]]
RefitOutputs = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, RefitReport, np.ndarray]
RefitFinished = tuple[int, list[ContextProposal], int, int, int, int, RefitReport]

# Mirrors science.assembly.alleles.gap_refit._CAVITY_GRID_BUDGET_BYTES without widening assembly.api imports.
_CAVITY_GRID_BUDGET_BYTES = 256 << 20
_CARRIED_TEMP_BUDGET_BYTES = 16 << 20


def _carried_marginals_chunk(cav_chunk: np.ndarray, k: int) -> np.ndarray:
    """float64[n_c, b_c, k]: per-sample marginal carrier probability (homozygote counted once)."""
    return (
        cav_chunk[:, :, :k, :].sum(axis=3)
        + cav_chunk[:, :, :, :k].sum(axis=2)
        - np.diagonal(cav_chunk, axis1=2, axis2=3)[:, :, :k]
    )


def _sum_carried_subbin_mass(cavity: np.ndarray, k: int) -> np.ndarray:
    """float64[k, B_sub]: sum per-sample carrier marginals in bounded sample chunks (zero 3x full temp)."""
    n, n_sub = int(cavity.shape[0]), int(cavity.shape[1])
    out = np.zeros((k, n_sub), dtype=np.float64)
    if n == 0 or k == 0 or n_sub == 0:
        return out
    per_sample = max(1, 3 * 8 * n_sub * k)
    step = max(1, min(n, _CARRIED_TEMP_BUDGET_BYTES // per_sample))
    for s0 in range(0, n, step):
        out += _carried_marginals_chunk(cavity[s0 : min(n, s0 + step)], k).sum(axis=0).T
    return np.ascontiguousarray(out, dtype=np.float64)


@kernel(
    overloads=(
        "i8[2], f64[2]*3, f64[3], b[2], f64[3]*2, i64*2, f64*2, "
        "i64[2], f64[1], i64[1], i64[2], f64[1]"
    ),
    cache=True, parallel=True, nogil=True,
)
def _refit_sites(
    result,
    probabilities,
    supporters,
    shells,
    gl,
    observed,
    cavity,
    cohort,
    start,
    stop,
    threshold,
    min_support,
    site_info,
    site_boundary,
    site_withheld,
    site_bands,
    settings,
):
    """Refit and release the alleles of sites [start, stop) of one bin. The support
    test is ``count >= min_support`` or ``mass > min_support + band`` (a carrier mass sitting
    exactly at the threshold, a sum of exact halves by the refit's symmetric founder prior, is
    withheld inside the band); site_bands[0, site] counts the carrier decisions inside
    the 1/2 band, site_bands[1, site] the founders whose support mass lies inside the threshold
    band (count below the threshold)."""
    band = settings[SETTING_HALF_BAND]
    for site in prange(start, stop):
        q, count, mass, shell, info, boundary, inside = site_release_marginals(
            gl[:, site], observed[:, site], cavity, cohort[:, site], settings
        )
        probabilities[:, site] = q
        supporters[:, site] = np.maximum(count, mass)
        shells[:, site - start] = shell
        site_info[:, site] = info
        site_boundary[site] = boundary
        site_bands[0, site] = inside
        mass_band = 0
        for i in range(len(result)):
            if count[i] < min_support and abs(mass[i] - min_support) <= band:
                mass_band += 1
        site_bands[1, site] = mass_band
        # Multi-basin Boltzmann marginals in site_release_marginals (W2B D05-14) already pull
        # basin-disagreeing founders toward 0.5 while letting unambiguous founders release cleanly;
        # drop whole-site INFO_MULTIMODAL abstention while keeping INFO_MULTIMODAL in site_info (D04-25).
        withheld = 0
        for i in range(len(result)):
            if count[i] >= min_support or mass[i] > min_support + band:
                if q[i] >= threshold or 1 - q[i] >= threshold:
                    if guard_withholds(q[i], shell[i], threshold, settings):
                        withheld += 1
                    elif q[i] >= threshold:
                        result[i, site] = 1
                    else:
                        result[i, site] = 0
        site_withheld[site] = withheld


_DUPLICATE_COMBINE_EPS = 1e-9


def _consensus_rows(released, inverse, count) -> np.ndarray:
    """int8[count, L]: per distinct row (``inverse`` maps each original row to it) the call reaching a
    strict ``>= 2/3`` supermajority among called original rows (uncalled rows abstain; a 1-vs-1 tie of
    two rows abstains as -1, while a single discordant copy out of >= 3 no longer wipes consensus, D04-61)."""
    released = np.asarray(released, dtype=np.int8)
    alt = np.zeros((count, released.shape[1]), dtype=np.int64)
    ref = np.zeros((count, released.shape[1]), dtype=np.int64)
    np.add.at(alt, inverse, (released == 1).astype(np.int64))
    np.add.at(ref, inverse, (released == 0).astype(np.int64))
    out = np.full((count, released.shape[1]), -1, dtype=np.int8)
    out[(alt > 0) & (alt >= 2 * ref)] = 1
    out[(ref > 0) & (ref >= 2 * alt)] = 0
    return np.ascontiguousarray(out)


def _combine_duplicates(posterior, support, inverse, count):
    """(posterior, support) per distinct local row: summed support, Laplace-regularized support-weighted
    mean posterior ``(weighted + eps * plain) / (total + members * eps)`` (exact plain mean at total == 0,
    C^infty smooth with no 0/0 cliff, D04-61)."""
    total = np.zeros((count, posterior.shape[1]))
    weighted = np.zeros((count, posterior.shape[1]))
    plain = np.zeros((count, posterior.shape[1]))
    members = np.bincount(inverse, minlength=count).astype(np.float64)
    for row, target in enumerate(inverse):
        total[target] += support[row]
        weighted[target] += support[row] * posterior[row]
        plain[target] += posterior[row]
    eps = _DUPLICATE_COMBINE_EPS
    denom = total + members[:, None] * eps
    posterior_out = np.where(denom > 0.0, (weighted + eps * plain) / np.where(denom > 0.0, denom, 1.0), 0.5)
    return posterior_out, total


def refit_task_bytes(
    samples: int, sites: int, blocks: int, founders: int, threads: int = 1, *,
    cavity_bins: int | None = None, zero_distances: bool = True,
) -> int:
    """Planned peak additional bytes of one component refit: its sites' GL, cohort-law and mask slices, the
    emission and cavity arrays as the refit holds them (whole (N, B_sub, S, S) arrays up to the 256 MiB grid
    budget, sample chunks and the streamed pass beyond it), the kernels' lane buffers, the refitted arrays and the
    site-posterior work (S = founders + 1); the terms are those of ``cavity_workspace_bytes``. Pass ``B_sub``
    (e.g. ``task.cavity_bins``) via ``cavity_bins`` or directly as ``blocks``."""
    bins = int(blocks) if cavity_bins is None else int(cavity_bins)
    return cavity_workspace_bytes(samples, sites, bins, founders, threads, zero_distances=zero_distances)


def refit_component(
    h: np.ndarray,
    gl: np.ndarray,
    observed: np.ndarray,
    starts: np.ndarray,
    stops: np.ndarray,
    intervals_morgans: np.ndarray,
    rate: float,
    config: ContextRefitParameters,
    unknown_mass: float,
    census_key: str | None = None,
    *,
    cohort: np.ndarray | None = None,
    reverse: bool,
    census_sink: CensusSink | None = None,
    claim_threads: Callable[[], object] = lambda: None,
    gap_parameters: GapRefitParameters = GapRefitParameters(),
    site_morgans: np.ndarray | None = None,
    scratch=None,
) -> RefitOutputs:
    """(refitted calls, ALT posterior, carrier support, per-bin posterior mean background copies
    (N, B), site-posterior report, released) of one component's founders ``h`` over its blocks' sites; the refitted
    calls are the refit's releases where it released (``released``, bool) and ``h`` elsewhere (except cells unmasked
    by cavity-zipper gap refit, which remain -1 unless released by the 1-carrier non-dropout gate).
    When ``site_morgans`` is supplied, blocks wider than ``cavity_max_bin_morgans`` (default 0.005 M = 0.50 cM)
    are subdivided symmetrically into equal-Morgan cavity sub-bins with exact own-span ``rho_b`` while masking
    decisions remain at whole-block granularity.
    ``cohort`` float[N, L, 2]: the cells' cohort homozygote shares in the coding of ``gl``, the law of the
    background state (a copy no founder explains; science.shared.misfit); None = the uniform allele law.
    ``census_key``: the component's key for the valley census of its carrier probabilities near
    1/2 (diagnostics only). ``claim_threads``: the caller's kernel boundary, called before each kernel (the caller's
    CPU share is re-read there; results do not depend on it)."""
    claim_threads()
    law = cohort_law(cohort, gl.shape[:2], copy=False)
    starts = np.ascontiguousarray(starts, dtype=np.int64)
    stops = np.ascontiguousarray(stops, dtype=np.int64)
    n_samples = int(gl.shape[0])
    n_blk = int(len(starts))
    k_rows = int(len(h))
    if n_samples == 0 or k_rows == 0 or h.shape[1] == 0 or n_blk == 0:
        empty_info = np.zeros((INFO_FIELDS, h.shape[1]), np.int64)
        empty_boundary = np.zeros(h.shape[1], dtype=np.float64)
        empty_withheld = np.zeros(h.shape[1], np.int64)
        empty_report: RefitReport = summarize_sites(empty_info, empty_boundary, empty_withheld)
        empty_report["half_band_sites"] = 0
        empty_report["support_band_sites"] = 0
        empty_slots = np.full((n_samples, n_blk), 2 if k_rows == 0 else 0, dtype=np.float64)
        return (
            h.copy(),
            np.full(h.shape, 0.5, dtype=np.float64),
            np.zeros(h.shape, dtype=np.float64),
            empty_slots,
            empty_report,
            np.zeros(h.shape, dtype=np.bool_),
        )
    mult = local_row_multiplicity(h, starts, stops)
    if site_morgans is not None:
        subbins_layout = build_cavity_subbins(
            starts, stops, site_morgans, max_bin_morgans=float(gap_parameters.cavity_max_bin_morgans)
        )
        sub_starts = subbins_layout.starts
        sub_stops = subbins_layout.stops
        blk_sub_starts = subbins_layout.block_sub_starts
        blk_sub_stops = subbins_layout.block_sub_stops
        sub_intervals = subbins_layout.intervals_morgans
    else:
        subbins_layout = None
        sub_starts = starts
        sub_stops = stops
        blk_sub_starts = np.arange(n_blk, dtype=np.int64)
        blk_sub_stops = np.arange(1, n_blk + 1, dtype=np.int64)
        sub_intervals = np.ascontiguousarray(intervals_morgans, dtype=np.float64)
    n_sub = int(len(sub_starts))
    states = k_rows + 1
    budget_bytes = _CAVITY_GRID_BUDGET_BYTES
    want_chunked = (
        n_samples > 1 and n_sub > 0 and k_rows > 0 and (8 * n_samples * n_sub * states * states) > budget_bytes
    )
    do_census = census_key is not None and census_enabled(census_sink)

    def _emit_census_chunk(cav_chunk: np.ndarray, sample_offset: int) -> None:
        carried = _carried_marginals_chunk(cav_chunk, k_rows)
        for sample, bin_index, founder in np.argwhere(np.abs(carried - 0.5) <= HALF_CENSUS_WINDOW):
            census(
                "ls.refit.half.band",
                f"{census_key}/b{int(bin_index)}/n{sample_offset + int(sample)}/f{int(founder)}",
                (0.0, float(carried[sample, bin_index, founder] - 0.5)),
                sink=census_sink,
            )

    def _compute_intact_1c(unm: np.ndarray, cm_blk: np.ndarray, cm_sb: np.ndarray) -> np.ndarray:
        est = np.any((~unm) & (cm_blk >= float(gap_parameters.established_carriers)), axis=1)
        out_1c = np.zeros((k_rows, n_blk), dtype=np.bool_)
        if n_blk >= 2 and n_samples > 0 and k_rows > 0:
            half_m = min(0.05, 0.25 * (single_max - single_min)) if single_max > single_min else 0.0
            sub_single = (cm_sb > max(0.0, single_min - half_m)) & (cm_sb < single_max + half_m)
            for b_i in range(n_blk):
                s0_i, s1_i = int(blk_sub_starts[b_i]), int(blk_sub_stops[b_i])
                if s0_i >= s1_i:
                    continue
                has_single = sub_single[:, s0_i] if (s1_i - s0_i == 1) else np.any(sub_single[:, s0_i:s1_i], axis=1)
                cand_r = est & (~unm[:, b_i]) & has_single
                if np.any(cand_r):
                    lo_i, hi_i = int(starts[b_i]), int(stops[b_i])
                    out_1c[:, b_i] = cand_r & np.any(h[:, lo_i:hi_i] >= 0, axis=1)
        return out_1c

    single_min = float(gap_parameters.single_carrier_min_mass)
    single_max = float(gap_parameters.single_carrier_max_mass)
    single_top_w = float(gap_parameters.single_carrier_top_weight)
    # The kernel writes only the calls it releases; the rest keep h below (the release mask is kept).
    result = np.full(h.shape, -1, dtype=h.dtype)
    probabilities = np.full(h.shape, 0.5)
    supporters = np.zeros(h.shape)
    max_width = int(np.max(stops - starts)) if n_blk else 0
    shells = np.zeros((k_rows, max(1, max_width)), dtype=np.float64)
    site_info = np.zeros((INFO_FIELDS, h.shape[1]), np.int64)
    site_boundary = np.zeros(h.shape[1])
    site_withheld = np.zeros(h.shape[1], np.int64)
    site_bands = np.zeros((2, h.shape[1]), np.int64)
    settings = SitePosteriorParameters().vector(reverse)
    nondrop_passed = np.zeros((k_rows, n_blk), dtype=np.bool_)
    recovered = np.zeros((k_rows, n_blk), dtype=np.bool_)
    gap_called_alleles = 0

    def _finish_single_carrier_block(
        b_i: int,
        unm: np.ndarray,
        i1c: np.ndarray,
        cm_sb: np.ndarray,
        cav_arg: np.ndarray,
        dom_by_row: dict[int, tuple] | None,
    ) -> None:
        nonlocal gap_called_alleles
        lo_i, hi_i = int(starts[b_i]), int(stops[b_i])
        s0_i, s1_i = int(blk_sub_starts[b_i]), int(blk_sub_stops[b_i])
        rel_starts = None if (s1_i - s0_i == 1) else (sub_starts[s0_i:s1_i] - lo_i)
        rel_stops = None if (s1_i - s0_i == 1) else (sub_stops[s0_i:s1_i] - lo_i)
        unm_blk = unm[:, b_i]
        intact_blk = i1c[:, b_i]
        multi_blk = site_info[INFO_MULTIMODAL, lo_i:hi_i] != 0
        q_eff_blk = probabilities[:, lo_i:hi_i].copy()
        blk_calls, blk_passed, _blk_nd, _blk_cnt = single_carrier_block_calls(
            h[:, lo_i:hi_i],
            unm_blk,
            gl[:, lo_i:hi_i],
            observed[:, lo_i:hi_i],
            cav_arg,
            probabilities[:, lo_i:hi_i],
            shells[:, : hi_i - lo_i],
            multi_blk,
            settings,
            gap_parameters,
            posterior_threshold=float(config.posterior_threshold),
            intact_blk=intact_blk,
            sub_starts=rel_starts,
            sub_stops=rel_stops,
            dom_by_row=dom_by_row,
            q_out=q_eff_blk,
        )
        half_m = min(0.05, 0.25 * (single_max - single_min)) if single_max > single_min else 0.0
        for r in np.flatnonzero(unm_blk):
            # Preserve _refit_sites multi-carrier calls above the 0/1-carrier regime while keeping
            # (r, b) in unmasked so withheld sites never fall back to the chimeric duplicate template.
            had_single = False
            cell_called = 0
            for sb_i in range(s0_i, s1_i):
                if float(cm_sb[r, sb_i]) < single_max + half_m:
                    had_single = True
                    sb_lo, sb_hi = int(sub_starts[sb_i]), int(sub_stops[sb_i])
                    multi_called = (result[r, sb_lo:sb_hi] >= 0) & (
                        supporters[r, sb_lo:sb_hi] >= max(2.0, float(config.min_support))
                    )
                    sb_calls = blk_calls[r, sb_lo - lo_i : sb_hi - lo_i]
                    sb_q = q_eff_blk[r, sb_lo - lo_i : sb_hi - lo_i]
                    result[r, sb_lo:sb_hi] = np.where(multi_called, result[r, sb_lo:sb_hi], sb_calls)
                    probabilities[r, sb_lo:sb_hi] = np.where(multi_called, probabilities[r, sb_lo:sb_hi], sb_q)
                    cell_called += int(np.count_nonzero((~multi_called) & (sb_calls >= 0)))
            if had_single and blk_passed[r]:
                nondrop_passed[r, b_i] = True
                gap_called_alleles += cell_called
                if cell_called > 0:
                    recovered[r, b_i] = True
        for r in np.flatnonzero(intact_blk):
            if blk_passed[r]:
                # Keep established intact single-carrier rows witnessed across selection rounds
                # without overwriting any multi-carrier site calls released by _refit_sites.
                fill_mask = (result[r, lo_i:hi_i] < 0) & (blk_calls[r] >= 0)
                result[r, lo_i:hi_i] = np.where(fill_mask, blk_calls[r], result[r, lo_i:hi_i])

    has_dup = n_samples > 0 and n_blk >= 2 and k_rows >= 2 and bool(np.any(mult >= 2))
    stream_ready = False
    stream_unmasked: np.ndarray | None = None
    stream_intact: np.ndarray | None = None
    stream_cm_sub: np.ndarray | None = None
    stream_sub_to_blk: np.ndarray | None = None
    stream_shells_sb = np.zeros((k_rows, 1), dtype=np.float64)
    stream_cur_blk = -1
    stream_dom: dict[int, tuple] | None = None
    empty_cav4 = np.empty((0, 0, 0, 0), dtype=np.float64)

    def _on_cavity_chunk(s0_c: int, _s1_c: int, cav_c: np.ndarray, _sl_c: np.ndarray) -> None:
        if do_census:
            _emit_census_chunk(cav_c, s0_c)

    def _on_cavity_subbin(sb_i: int, cav_sb: np.ndarray, res_u: object) -> None:
        nonlocal stream_ready, stream_unmasked, stream_intact, stream_cm_sub, stream_sub_to_blk
        nonlocal stream_shells_sb, stream_cur_blk, stream_dom
        if not stream_ready:
            stream_unmasked = res_u.unmasked  # type: ignore[attr-defined]
            cm_blk_u = res_u.carrier_mass  # type: ignore[attr-defined]
            cm_sub_u = res_u.sub_carrier_mass  # type: ignore[attr-defined]
            stream_cm_sub = cm_blk_u if (cm_sub_u is None and n_sub == n_blk) else cm_sub_u
            assert stream_unmasked is not None and stream_cm_sub is not None
            stream_intact = _compute_intact_1c(stream_unmasked, cm_blk_u, stream_cm_sub)
            s2b = np.empty(n_sub, dtype=np.int64)
            for b_i in range(n_blk):
                s2b[int(blk_sub_starts[b_i]) : int(blk_sub_stops[b_i])] = b_i
            stream_sub_to_blk = s2b
            stream_ready = True
        assert (
            stream_unmasked is not None
            and stream_intact is not None
            and stream_cm_sub is not None
            and stream_sub_to_blk is not None
        )
        b_i = int(stream_sub_to_blk[sb_i])
        lo_i, s0_i, s1_i = int(starts[b_i]), int(blk_sub_starts[b_i]), int(blk_sub_stops[b_i])
        sb_lo, sb_hi = int(sub_starts[sb_i]), int(sub_stops[sb_i])
        if s1_i - s0_i == 1:
            claim_threads()
            _refit_sites(
                result, probabilities, supporters, shells, gl, observed, cav_sb, law,
                lo_i, int(stops[b_i]), float(config.posterior_threshold), float(config.min_support),
                site_info, site_boundary, site_withheld, site_bands, settings,
            )
            if np.any(stream_unmasked[:, b_i]) or np.any(stream_intact[:, b_i]):
                _finish_single_carrier_block(b_i, stream_unmasked, stream_intact, stream_cm_sub, cav_sb, None)
            return
        sb_len = sb_hi - sb_lo
        if stream_shells_sb.shape[1] < max(1, sb_len):
            stream_shells_sb = np.zeros((k_rows, max(1, sb_len)), dtype=np.float64)
        else:
            stream_shells_sb[:, : max(1, sb_len)] = 0.0
        claim_threads()
        _refit_sites(
            result, probabilities, supporters, stream_shells_sb, gl, observed, cav_sb, law,
            sb_lo, sb_hi, float(config.posterior_threshold), float(config.min_support),
            site_info, site_boundary, site_withheld, site_bands, settings,
        )
        shells[:, sb_lo - lo_i : sb_hi - lo_i] = stream_shells_sb[:, :sb_len]
        if np.any(stream_unmasked[:, b_i]) or np.any(stream_intact[:, b_i]):
            unm_blk = stream_unmasked[:, b_i]
            active_rows = np.flatnonzero(unm_blk | (stream_intact[:, b_i] & (~unm_blk)))
            m_b = s1_i - s0_i
            if b_i != stream_cur_blk:
                stream_cur_blk = b_i
                stream_dom = {
                    int(r): ([-1] * m_b, [()] * m_b, [None] * m_b, [0.0] * m_b) for r in active_rows
                }
            assert stream_dom is not None
            u_off = sb_i - s0_i
            w_sb = (
                cav_sb[:, :k_rows, :].sum(axis=2)
                + cav_sb[:, :, :k_rows].sum(axis=1)
                - np.diagonal(cav_sb, axis1=1, axis2=2)[:, :k_rows]
            )
            for r in active_rows:
                r_int = int(r)
                st_r, pt_r, pw_r, wc_r = _dominant_single_carrier_subbin(
                    w_sb[:, r_int], cav_sb, r_int, k_rows, unm_blk, single_min, single_max, single_top_w
                )
                stream_dom[r_int][0][u_off] = st_r
                stream_dom[r_int][1][u_off] = pt_r
                stream_dom[r_int][2][u_off] = pw_r
                stream_dom[r_int][3][u_off] = wc_r
            if sb_i == s1_i - 1:
                _finish_single_carrier_block(b_i, stream_unmasked, stream_intact, stream_cm_sub, empty_cav4, stream_dom)
                stream_cur_blk = -1
                stream_dom = None

    cavity: np.ndarray | None = None
    if has_dup:
        unmask = cavity_zipper_unmask(
            h,
            mult,
            gl,
            observed,
            law,
            starts,
            stops,
            intervals_morgans,
            float(rate),
            float(unknown_mass),
            gap_parameters,
            return_cavity=not want_chunked,
            claim_threads=claim_threads,
            site_morgans=site_morgans,
            subbins=subbins_layout,
            on_cavity_chunk=_on_cavity_chunk if want_chunked else None,
            on_cavity_subbin=_on_cavity_subbin if want_chunked else None,
            stream_budget_bytes=budget_bytes,
            count_band_override=BACKGROUND_COUNT_BAND,
            scratch=scratch,
        )
        unmasked = unmask.unmasked
        carrier_mass = unmask.carrier_mass
        assert unmask.expected_bg_copies is not None
        slots = unmask.expected_bg_copies
        cavity = unmask.cavity
        if cavity is not None:
            if unmask.subbins is not None:
                sub_starts = unmask.subbins.starts
                sub_stops = unmask.subbins.stops
                blk_sub_starts = unmask.subbins.block_sub_starts
                blk_sub_stops = unmask.subbins.block_sub_stops
            n_sub = int(len(sub_starts))
            if unmask.sub_carrier_mass is not None:
                car_mass_sub = unmask.sub_carrier_mass
            elif n_sub == n_blk:
                car_mass_sub = carrier_mass
            else:
                car_mass_sub = _sum_carried_subbin_mass(cavity, k_rows)
    elif want_chunked:
        unmask = cavity_zipper_unmask(
            h,
            mult,
            gl,
            observed,
            law,
            starts,
            stops,
            intervals_morgans,
            float(rate),
            float(unknown_mass),
            gap_parameters,
            return_cavity=False,
            claim_threads=claim_threads,
            site_morgans=site_morgans,
            subbins=subbins_layout,
            on_cavity_chunk=_on_cavity_chunk,
            on_cavity_subbin=_on_cavity_subbin,
            stream_budget_bytes=budget_bytes,
            count_band_override=BACKGROUND_COUNT_BAND,
            scratch=scratch,
        )
        unmasked = unmask.unmasked
        assert unmask.expected_bg_copies is not None
        slots = unmask.expected_bg_copies
    else:
        cavity, _uncalled = _emission_grid(h, gl, observed, law, sub_starts, sub_stops)
        claim_threads()
        slots_sub = np.zeros((n_samples, n_sub))
        _carrier_weights(cavity, sub_intervals, float(rate), float(unknown_mass), BACKGROUND_COUNT_BAND,
                         expected_out=slots_sub)
        if n_sub == n_blk:
            slots = slots_sub
        else:
            slots = np.zeros((n_samples, n_blk))
            for b in range(n_blk):
                s0, s1 = int(blk_sub_starts[b]), int(blk_sub_stops[b])
                if s0 < s1:
                    sizes = (sub_stops[s0:s1] - sub_starts[s0:s1]).astype(np.float64)
                    slots[:, b] = (slots_sub[:, s0:s1] @ sizes) / max(float(sizes.sum()), 1.0)
        unmasked = np.zeros((k_rows, n_blk), dtype=np.bool_)
        if n_samples > 0 and k_rows > 0 and n_sub > 0:
            car_mass_sub = _sum_carried_subbin_mass(cavity, k_rows)
            if n_sub == n_blk:
                carrier_mass = car_mass_sub
            else:
                carrier_mass = np.zeros((k_rows, n_blk), dtype=np.float64)
                for b in range(n_blk):
                    s0, s1 = int(blk_sub_starts[b]), int(blk_sub_stops[b])
                    if s0 >= s1:
                        continue
                    if s1 - s0 == 1:
                        carrier_mass[:, b] = car_mass_sub[:, s0]
                    else:
                        w_sub = (sub_stops[s0:s1] - sub_starts[s0:s1]).astype(np.float64)
                        carrier_mass[:, b] = (car_mass_sub[:, s0:s1] * w_sub[None, :]).sum(axis=1) / max(
                            float(w_sub.sum()), 1.0
                        )
        else:
            car_mass_sub = np.zeros((k_rows, n_sub), dtype=np.float64)
            carrier_mass = np.zeros((k_rows, n_blk), dtype=np.float64)

    if cavity is not None:
        intact_1c = _compute_intact_1c(unmasked, carrier_mass, car_mass_sub)
        if do_census and n_samples > 0 and k_rows > 0 and n_sub > 0:
            per_sample = max(1, 3 * 8 * n_sub * k_rows)
            step = max(1, min(n_samples, _CARRIED_TEMP_BUDGET_BYTES // per_sample))
            for s0_c in range(0, n_samples, step):
                _emit_census_chunk(cavity[s0_c : min(n_samples, s0_c + step)], s0_c)
        # Reuse one C-contiguous (N, S, S) bin buffer across sub-bins instead of duplicating the full
        # 4-D (N, B_sub, S, S) cavity tensor (cuts peak extra RAM by B_sub-fold, ~80x on large components).
        cavity_bin = np.empty((cavity.shape[0], cavity.shape[2], cavity.shape[3]), dtype=np.float64)
        for b in range(n_blk):
            lo, hi = int(starts[b]), int(stops[b])
            s0, s1 = int(blk_sub_starts[b]), int(blk_sub_stops[b])
            if s1 - s0 == 1:
                np.copyto(cavity_bin, cavity[:, s0])
                claim_threads()
                _refit_sites(
                    result,
                    probabilities,
                    supporters,
                    shells,
                    gl,
                    observed,
                    cavity_bin,
                    law,
                    lo,
                    hi,
                    float(config.posterior_threshold),
                    float(config.min_support),
                    site_info,
                    site_boundary,
                    site_withheld,
                    site_bands,
                    settings,
                )
            else:
                for sb in range(s0, s1):
                    sb_lo, sb_hi = int(sub_starts[sb]), int(sub_stops[sb])
                    shells_sb = np.zeros((k_rows, max(1, sb_hi - sb_lo)), dtype=np.float64)
                    np.copyto(cavity_bin, cavity[:, sb])
                    claim_threads()
                    _refit_sites(
                        result,
                        probabilities,
                        supporters,
                        shells_sb,
                        gl,
                        observed,
                        cavity_bin,
                        law,
                        sb_lo,
                        sb_hi,
                        float(config.posterior_threshold),
                        float(config.min_support),
                        site_info,
                        site_boundary,
                        site_withheld,
                        site_bands,
                        settings,
                    )
                    shells[:, sb_lo - lo : sb_hi - lo] = shells_sb[:, : sb_hi - sb_lo]

            if np.any(unmasked[:, b]) or np.any(intact_1c[:, b]):
                cav_arg = cavity_bin if (s1 - s0 == 1) else np.ascontiguousarray(cavity[:, s0:s1], dtype=np.float64)
                _finish_single_carrier_block(b, unmasked, intact_1c, car_mass_sub, cav_arg, None)
    released = result >= 0
    if np.any(unmasked):
        masked_sites = np.zeros(h.shape, dtype=np.bool_)
        for b in np.flatnonzero(np.any(unmasked, axis=0)):
            masked_sites[unmasked[:, b], int(starts[b]) : int(stops[b])] = True
        result = np.where(released, result, np.where(masked_sites, -1, h)).astype(h.dtype)
    else:
        result = np.where(released, result, h).astype(h.dtype)
    report: RefitReport = summarize_sites(site_info, site_boundary, site_withheld)
    report["half_band_sites"] = int(np.count_nonzero(site_bands[0]))
    report["support_band_sites"] = int(np.count_nonzero(site_bands[1]))
    if np.any(unmasked):
        report["gap_refit_unmasked_cells"] = int(np.count_nonzero(unmasked))
        report["gap_refit_unmasked_blocks"] = int(np.count_nonzero(np.any(unmasked, axis=0)))
        report["gap_refit_nondrop_passed_cells"] = int(np.count_nonzero(nondrop_passed))
        report["gap_refit_nondrop_passed_blocks"] = int(np.count_nonzero(np.any(nondrop_passed, axis=0)))
        report["gap_refit_recovered_cells"] = int(np.count_nonzero(recovered))
        report["gap_refit_recovered_blocks"] = int(np.count_nonzero(np.any(recovered, axis=0)))
        report["gap_refit_called_alleles"] = int(gap_called_alleles)
        report["_gap_refit_unmasked"] = [(int(r), int(b)) for r, b in np.argwhere(unmasked)]
    return result, probabilities, supporters, slots, report, released


@dataclass(frozen=True)
class ContextRefitTask:
    """One component's immutable context-refit boundary (LS26); arrays are read-only inputs.

    h/template int8[K,L], columns int64[L], starts/stops int64[B], intervals float64[B-1]
    in Morgans, carriers float64[K], optional site_morgans float64[L] in Morgans.
    members indexes the input LocalPanels.
    """

    index: int = record_field("state", dtype="int", units="component")
    members: tuple[int, ...] = record_field("state", axes=("B",), dtype="tuple[int]", units="block")
    h: np.ndarray = record_field("state", axes=("K", "L_component"), dtype="int8", units="allele")
    columns: np.ndarray = record_field("state", axes=("L_component",), dtype="int64", units="site")
    starts: np.ndarray = record_field("state", axes=("B",), dtype="int64", units="site")
    stops: np.ndarray = record_field("state", axes=("B",), dtype="int64", units="site")
    intervals_morgans: np.ndarray = record_field("state", axes=("B_minus_one",), dtype="float64", units="Morgans")
    rate: float = record_field("state", dtype="float64", units="1/Morgan")
    config: ContextRefitParameters = record_field("state", dtype="ContextRefitParameters")
    unknown_mass: float = record_field("state", dtype="float64", units="probability")
    census_key: str | None = record_field("diagnostic", dtype="str | None")
    template: np.ndarray = record_field("state", axes=("K", "L_component"), dtype="int8", units="allele")
    block_ids: tuple[int, ...] = record_field("state", axes=("B",), dtype="tuple[int]", units="block")
    carriers: np.ndarray = record_field("state", axes=("K",), dtype="float64", units="count")
    search_alleles_reversed: bool = record_field("obs", dtype="bool", default=False)
    site_morgans: np.ndarray | None = record_field(
        "state", axes=("L_component",), dtype="float64 | None", units="Morgans", default=None
    )

    def __post_init__(self) -> None:
        freeze_record_arrays(self)

    def cavity_layout(self) -> tuple[int, bool]:
        """Cavity bin count and whether a zero-distance edge can use a merged-emission slab."""
        if self.site_morgans is None or not len(self.starts):
            intervals = self.intervals_morgans
            bins = len(self.starts)
        else:
            layout = build_cavity_subbins(
                self.starts, self.stops, self.site_morgans,
                max_bin_morgans=float(GapRefitParameters().cavity_max_bin_morgans),
            )
            bins, intervals = len(layout.starts), layout.intervals_morgans
        return bins, bool(np.any(float(self.rate) * intervals == 0.0))

    @property
    def cavity_bins(self) -> int:
        """Number of cavity HMM bins (sub-bins when ``site_morgans`` is populated, else blocks)."""
        return self.cavity_layout()[0]


def finish_component(task: ContextRefitTask, outputs: RefitOutputs, observed: np.ndarray) -> RefitFinished:
    """Finish one component into its member blocks without scheduling or evidence I/O.

    observed is bool[N,L_component]. The refit owns outputs and this function fills
    its withheld calls from the released template (excluding cells unmasked by cavity-zipper
    gap refit, which must not fall back to chimeric duplicates). Input task arrays are unchanged.
    Returns the component index, block proposals, changed/fill/site/founder counts,
    and the site-posterior report. Duplicate inference rows use consensus calls; local duplicates sum support.
    """
    result, q, support, slots, report, released = outputs
    template = task.template
    block_ids, starts, stops, carriers = task.block_ids, task.starts, task.stops, task.carriers
    index = task.index
    unmasked_pairs = report.get("_gap_refit_unmasked")
    if unmasked_pairs:
        report = {key: value for key, value in report.items() if key != "_gap_refit_unmasked"}
        masked_sites = np.zeros(result.shape, dtype=np.bool_)
        for r, b in unmasked_pairs:
            masked_sites[int(r), int(starts[int(b)]) : int(stops[int(b)])] = True
        fallback_val = np.where(masked_sites, -1, template)
    else:
        # A withheld allele keeps the component's consensus released (completion-filled) template,
        # never leaking non-consensus inference `h` from refit_component when `released` is False.
        fallback_val = template
    released_mask = np.asarray(released, dtype=np.bool_) & (result >= 0)
    result = np.where(released_mask, result, fallback_val).astype(result.dtype, copy=False)
    changes = int(((result >= 0) & (template >= 0) & (result != template)).sum())
    fills = int(((result >= 0) & (template < 0)).sum())
    proposals = []
    for block, lo, hi, block_slots in zip(block_ids, starts, stops, slots.T, strict=True):
        rows = result[:, lo:hi]
        # Distinct local rows in content order. Founders whose local rows are equal carry the same local
        # haplotype: its support is their summed support and its ALT posterior their support-weighted mean
        # (order-independent across duplicate founders).
        local, inverse = unique_rows(rows, return_inverse=True)
        posterior_alt, local_support = _combine_duplicates(q[:, lo:hi], support[:, lo:hi], inverse, len(local))
        # A distinct local row's call is witnessed when the refit released it for one of its founders (equal rows
        # carry equal calls).
        witnessed = np.zeros(local.shape, dtype=np.bool_)
        np.logical_or.at(witnessed, inverse, released_mask[:, lo:hi])
        witnessed &= local >= 0
        depth = np.any(observed[:, lo:hi], axis=1)
        # Assembled founders per distinct local row (``carriers``: per refitted row, its duplicate inference rows).
        multiplicity = np.bincount(inverse, weights=carriers, minlength=len(local)).astype(np.int64)
        if task.search_alleles_reversed:
            # Complement alleles back without re-sorting rows so canonical-frame row identity is preserved under
            # REF/ALT exchange (matching discovery and rounds.select_task).
            local = complement_calls(local)
            posterior_alt = 1.0 - posterior_alt
        proposals.append(
            ContextProposal(
                block=block,
                covered=True,
                calls=np.ascontiguousarray(local),
                posterior_alt=posterior_alt,
                support=local_support,
                unknown_slots=np.where(depth, block_slots, 2.0),
                multiplicity=multiplicity,
                witnessed=witnessed,
            )
        )
    return index, proposals, changes, fills, int(result.shape[1]), len(result), report


def refit_tasks(
    panels: Sequence[LocalPanel],
    components: Sequence[ComponentPanel],
    observed: np.ndarray,
    positions: np.ndarray,
    genetic_map: ChromosomeGeneticMap,
    parameters: SelectionParameters,
    *,
    unknown_mass: float,
    census_key: str | None = None,
    search_alleles_reversed: bool = False,
) -> tuple[tuple[ContextRefitTask, ...], int]:
    """Describe the completely covered context components in original component order.

    positions is int64[L_contig] in bp; observed is bool[N,L_contig]. No arrays are
    mutated. Coverage compares concatenated complete block positions exactly;
    partial components increment skipped. Block intervals are computed between adjacent
    endpoint Morgan midpoints ``0.5 * (M[start] + M[stop - 1])`` (mirror-symmetric and
    invariant to skewed SNP density) alongside per-site ``site_morgans`` for H5 sub-binning.
    Returns immutable task records and skips.
    ``unknown_mass``: the contig's estimate of the unexplained copy's mass (contracts.discovery.UnexplainedCopyEstimate),
    the background state's mass of the refit's bin-level HMM.
    """
    evidence_positions = positions
    refit_config = parameters.context_refit
    redraw_rate = parameters.model.redraw_rate_per_morgan
    non_empty_idx = np.asarray([i for i, panel in enumerate(panels) if len(panel.positions) > 0], dtype=np.intp)
    if len(non_empty_idx) == 0 or len(components) == 0:
        return (), 0
    first_positions = np.asarray([panels[int(i)].positions[0] for i in non_empty_idx], dtype=np.int64)
    last_positions = np.asarray([panels[int(i)].positions[-1] for i in non_empty_idx], dtype=np.int64)
    blocks_sorted = len(first_positions) <= 1 or bool(
        np.all(first_positions[1:] >= first_positions[:-1]) and np.all(last_positions[1:] >= last_positions[:-1])
    )
    # In the pipeline panels and components are disjoint and ordered. Project the
    # boundaries once, including any gaps where uninformative blocks were omitted.
    first_columns = insertion_indices(evidence_positions, first_positions)
    if blocks_sorted:
        comp_non_empty = [i for i, c in enumerate(components) if len(c.positions) > 0]
        left = np.zeros(len(components), dtype=np.intp)
        right = np.zeros(len(components), dtype=np.intp)
        if comp_non_empty:
            left[comp_non_empty] = insertion_indices(
                first_positions, np.asarray([components[i].positions[0] for i in comp_non_empty], dtype=np.int64)
            )
            right[comp_non_empty] = insertion_indices(
                last_positions,
                np.asarray([components[i].positions[-1] for i in comp_non_empty], dtype=np.int64),
                right=True,
            )
    tasks, skipped = [], 0
    for index, component in enumerate(components):
        positions = np.asarray(component.positions)
        if len(positions) == 0:
            continue
        if blocks_sorted:
            local_members = np.arange(left[index], right[index], dtype=np.intp)
        else:
            local_members = np.flatnonzero((first_positions >= positions[0]) & (last_positions <= positions[-1]))
        if not len(local_members):
            continue
        members = non_empty_idx[local_members]
        if not np.array_equal(np.concatenate([panels[int(b)].positions for b in members]), positions):
            skipped += 1
            continue
        inference = np.asarray(component.inference, np.int8)
        released = np.asarray(component.released)
        # Deduplicate, fit and release in the common coding so a REF/ALT swap
        # preserves both the row order and the oriented site-posterior search.
        if search_alleles_reversed:
            inference = complement_calls(inference)
            released = complement_calls(released)
        # Distinct founder rows in content order; the released template of duplicate inference
        # rows is their consensus (an allele where every duplicate's released call
        # agrees, -1 where they disagree).
        h, inverse = unique_rows(inference, return_inverse=True)
        h = np.ascontiguousarray(h)
        template = _consensus_rows(released, inverse, len(h))
        lengths = [panels[int(b)].sites for b in members]
        starts = np.r_[0, np.cumsum(lengths)[:-1]].astype(np.int64)
        stops = np.r_[starts[1:], len(positions)].astype(np.int64)
        site_morgans = (
            np.asarray(genetic_map.interval_morgans(positions[0], positions), dtype=np.float64)
            if len(positions)
            else np.empty(0, dtype=np.float64)
        )
        # Mirror-symmetric Morgan gaps between block endpoint midpoints 0.5 * (M[start] + M[stop - 1]).
        intervals_morgans = endpoint_midpoint_intervals(site_morgans, starts, stops)
        rate = float(redraw_rate)
        columns = np.repeat(first_columns[local_members] - starts, lengths) + np.arange(len(positions), dtype=np.int64)
        if np.any(columns >= len(evidence_positions)) or not np.array_equal(evidence_positions[columns], positions):
            raise ValueError("context block sites are missing from the evidence axis")
        tasks.append(
            ContextRefitTask(
                index=index,
                members=tuple(int(b) for b in members),
                h=h,
                columns=columns,
                starts=starts,
                stops=stops,
                intervals_morgans=intervals_morgans,
                rate=rate,
                config=refit_config,
                unknown_mass=unknown_mass,
                census_key=census_key,
                template=template,
                block_ids=tuple(panels[int(b)].block for b in members),
                carriers=np.bincount(inverse, minlength=len(h)).astype(np.float64),
                search_alleles_reversed=search_alleles_reversed,
                site_morgans=site_morgans,
            )
        )
    return tuple(tasks), skipped
