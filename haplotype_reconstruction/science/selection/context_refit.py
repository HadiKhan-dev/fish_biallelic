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
The component stores one N x B x S x S workspace for bin emissions and cavity weights.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numba import prange, types

from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.panels import ComponentPanel, LocalPanel
from ...contracts.roles import freeze_record_arrays, record_field
from ...contracts.selection import ContextProposal
from ...core.kernels import kernel
from ...core.ties import census, census_enabled
from ..assembly.api import (
    INFO_FIELDS,
    INFO_MULTIMODAL,
    SETTING_HALF_BAND,
    GapRefitParameters,
    SitePosteriorParameters,
    build_cavity_subbins,
    cavity_carrier_weights as _carrier_weights,
    cavity_carrier_weights_lanes as _carrier_weights_lanes,
    cavity_emission_grid as _emission_grid,
    cavity_workspace_bytes,
    cavity_zipper_unmask,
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


@kernel(
    overloads=(
        (
            types.Array(types.int8, 2, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.boolean, 2, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.Array(types.float64, 3, "C", readonly=False),
            types.int64,
            types.int64,
            types.float64,
            types.float64,
            types.Array(types.int64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
            types.Array(types.int64, 1, "C", readonly=False),
            types.Array(types.int64, 2, "C", readonly=False),
            types.Array(types.float64, 1, "C", readonly=False),
        ),
    ),
    cache=True,
    parallel=True,
    nogil=True,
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
        if info[INFO_MULTIMODAL]:
            # Two comparable, unconnected posterior basins: release nothing here.
            site_withheld[site] = 0
            continue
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


def _consensus_rows(released, inverse, count) -> np.ndarray:
    """int8[count, L]: per distinct row (``inverse`` maps each original row to it) the call on which
    all its original rows' released calls agree (uncalled rows abstain), -1 where called rows differ
    or none is called."""
    released = np.asarray(released, dtype=np.int8)
    alt = np.zeros((count, released.shape[1]), dtype=np.int64)
    ref = np.zeros((count, released.shape[1]), dtype=np.int64)
    np.add.at(alt, inverse, (released == 1).astype(np.int64))
    np.add.at(ref, inverse, (released == 0).astype(np.int64))
    out = np.full((count, released.shape[1]), -1, dtype=np.int8)
    out[(alt > 0) & (ref == 0)] = 1
    out[(ref > 0) & (alt == 0)] = 0
    return np.ascontiguousarray(out)


def _combine_duplicates(posterior, support, inverse, count):
    """(posterior, support) per distinct local row: summed support, support-weighted mean posterior
    (the plain mean where the support is zero)."""
    total = np.zeros((count, posterior.shape[1]))
    weighted = np.zeros((count, posterior.shape[1]))
    plain = np.zeros((count, posterior.shape[1]))
    members = np.bincount(inverse, minlength=count).astype(np.float64)
    for row, target in enumerate(inverse):
        total[target] += support[row]
        weighted[target] += support[row] * posterior[row]
        plain[target] += posterior[row]
    mean = plain / members[:, None]
    return np.where(total > 0, weighted / np.where(total > 0, total, 1.0), mean), total


def refit_task_bytes(
    samples: int, sites: int, blocks: int, founders: int, threads: int = 1, *, cavity_bins: int | None = None
) -> int:
    """Planned peak additional bytes of one component refit: its sites' GL, cohort-law and mask slices,
    the (N, B_sub, S, S) emission and cavity arrays, each active thread's reused (B_sub, S, S) forward
    buffer, the refitted arrays and the site-posterior work (S = founders + 1). Pass ``B_sub`` (e.g.
    ``task.cavity_bins``) via ``cavity_bins`` or directly as ``blocks``."""
    bins = int(blocks) if cavity_bins is None else int(cavity_bins)
    return cavity_workspace_bytes(samples, sites, bins, founders, threads)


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
) -> RefitOutputs:
    """(refitted calls, ALT posterior, carrier support, per-bin MAP background-copy counts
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
    n_blk = int(len(starts))
    k_rows = int(len(h))
    mult = local_row_multiplicity(h, starts, stops)
    if gl.shape[0] > 0 and n_blk >= 2 and k_rows >= 2 and np.any(mult >= 2):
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
            return_cavity=True,
            claim_threads=claim_threads,
            site_morgans=site_morgans,
        )
        unmasked = unmask.unmasked
        carrier_mass = unmask.carrier_mass
        assert unmask.cavity is not None and unmask.slots is not None
        cavity = unmask.cavity
        slots = unmask.slots
        if unmask.subbins is not None:
            sub_starts = unmask.subbins.starts
            sub_stops = unmask.subbins.stops
            blk_sub_starts = unmask.subbins.block_sub_starts
            blk_sub_stops = unmask.subbins.block_sub_stops
        else:
            sub_starts = starts
            sub_stops = stops
            blk_sub_starts = np.arange(n_blk, dtype=np.int64)
            blk_sub_stops = np.arange(1, n_blk + 1, dtype=np.int64)
        n_sub = int(len(sub_starts))
        if unmask.sub_carrier_mass is not None:
            car_mass_sub = unmask.sub_carrier_mass
        elif n_sub == n_blk:
            car_mass_sub = carrier_mass
        else:
            carried_all = (
                cavity[:, :, :k_rows, :].sum(axis=3)
                + cavity[:, :, :, :k_rows].sum(axis=2)
                - np.diagonal(cavity, axis1=2, axis2=3)[:, :, :k_rows]
            )
            car_mass_sub = np.ascontiguousarray(carried_all.sum(axis=0).T, dtype=np.float64)
    else:
        if site_morgans is not None:
            sub_layout = build_cavity_subbins(
                starts, stops, site_morgans, max_bin_morgans=float(gap_parameters.cavity_max_bin_morgans)
            )
            sub_starts = sub_layout.starts
            sub_stops = sub_layout.stops
            blk_sub_starts = sub_layout.block_sub_starts
            blk_sub_stops = sub_layout.block_sub_stops
            sub_intervals = sub_layout.intervals_morgans
        else:
            sub_starts = starts
            sub_stops = stops
            blk_sub_starts = np.arange(n_blk, dtype=np.int64)
            blk_sub_stops = np.arange(1, n_blk + 1, dtype=np.int64)
            sub_intervals = np.ascontiguousarray(intervals_morgans, dtype=np.float64)
        n_sub = int(len(sub_starts))
        cavity, _uncalled = _emission_grid(h, gl, observed, law, sub_starts, sub_stops)
        claim_threads()
        slots_sub = _carrier_weights(cavity, sub_intervals, float(rate), float(unknown_mass), BACKGROUND_COUNT_BAND)
        if n_sub == n_blk:
            slots = slots_sub
        else:
            slots = np.zeros((int(gl.shape[0]), n_blk), dtype=np.int8)
            for b in range(n_blk):
                s0, s1 = int(blk_sub_starts[b]), int(blk_sub_stops[b])
                if s0 < s1:
                    slots[:, b] = slots_sub[:, s0] if (s1 - s0 == 1) else slots_sub[:, s0:s1].max(axis=1)
        unmasked = np.zeros((k_rows, n_blk), dtype=np.bool_)
        if gl.shape[0] > 0 and k_rows > 0 and n_sub > 0:
            carried_all = (
                cavity[:, :, :k_rows, :].sum(axis=3)
                + cavity[:, :, :, :k_rows].sum(axis=2)
                - np.diagonal(cavity, axis1=2, axis2=3)[:, :, :k_rows]
            )
            car_mass_sub = np.ascontiguousarray(carried_all.sum(axis=0).T, dtype=np.float64)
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

    established = np.any((~unmasked) & (carrier_mass >= float(gap_parameters.established_carriers)), axis=1)
    single_min = float(gap_parameters.single_carrier_min_mass)
    single_max = float(gap_parameters.single_carrier_max_mass)
    intact_1c = np.zeros((k_rows, n_blk), dtype=np.bool_)
    if n_blk >= 2 and gl.shape[0] > 0 and k_rows > 0:
        sub_single = (car_mass_sub >= single_min) & (car_mass_sub <= single_max)
        for b in range(n_blk):
            s0, s1 = int(blk_sub_starts[b]), int(blk_sub_stops[b])
            if s0 >= s1:
                continue
            has_single = sub_single[:, s0] if (s1 - s0 == 1) else np.any(sub_single[:, s0:s1], axis=1)
            cand_r = established & (~unmasked[:, b]) & has_single
            if np.any(cand_r):
                lo_b, hi_b = int(starts[b]), int(stops[b])
                intact_1c[:, b] = cand_r & np.any(h[:, lo_b:hi_b] >= 0, axis=1)
    if census_key is not None and census_enabled(census_sink):
        k = len(h)
        carried = (
            cavity[:, :, :k, :].sum(axis=3)
            + cavity[:, :, :, :k].sum(axis=2)
            - np.diagonal(cavity, axis1=2, axis2=3)[:, :, :k]
        )
        for sample, bin_index, founder in np.argwhere(np.abs(carried - 0.5) <= HALF_CENSUS_WINDOW):
            census(
                "ls.refit.half.band",
                f"{census_key}/b{bin_index}/n{sample}/f{founder}",
                (0.0, float(carried[sample, bin_index, founder] - 0.5)),
                sink=census_sink,
            )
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
    # Transpose cavity once from (N, B_sub, S, S) to C-contiguous (B_sub, N, S, S) so every
    # bin slice cavity_bn[sb] is already C-contiguous (N, S, S) for _refit_sites and single-bin
    # single_carrier_block_calls without strided 4-D site reads or per-block copies.
    cavity_bn = np.swapaxes(cavity, 0, 1).copy(order="C")
    del cavity
    for b in range(n_blk):
        lo, hi = int(starts[b]), int(stops[b])
        s0, s1 = int(blk_sub_starts[b]), int(blk_sub_stops[b])
        if s1 - s0 == 1:
            claim_threads()
            _refit_sites(
                result,
                probabilities,
                supporters,
                shells,
                gl,
                observed,
                cavity_bn[s0],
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
                claim_threads()
                _refit_sites(
                    result,
                    probabilities,
                    supporters,
                    shells_sb,
                    gl,
                    observed,
                    cavity_bn[sb],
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
            if s1 - s0 == 1:
                cav_arg = cavity_bn[s0]
                rel_starts: np.ndarray | None = None
                rel_stops: np.ndarray | None = None
            else:
                cav_arg = np.ascontiguousarray(np.swapaxes(cavity_bn[s0:s1], 0, 1), dtype=np.float64)
                rel_starts = sub_starts[s0:s1] - lo
                rel_stops = sub_stops[s0:s1] - lo
            unm_blk = unmasked[:, b]
            intact_blk = intact_1c[:, b]
            multi_blk = site_info[INFO_MULTIMODAL, lo:hi] != 0
            blk_calls, blk_passed, _blk_nd, _blk_cnt = single_carrier_block_calls(
                h[:, lo:hi],
                unm_blk,
                gl[:, lo:hi],
                observed[:, lo:hi],
                cav_arg,
                probabilities[:, lo:hi],
                shells[:, : hi - lo],
                multi_blk,
                settings,
                gap_parameters,
                posterior_threshold=float(config.posterior_threshold),
                intact_blk=intact_blk,
                sub_starts=rel_starts,
                sub_stops=rel_stops,
            )
            for r in np.flatnonzero(unm_blk):
                # Preserve _refit_sites multi-carrier calls above the 0/1-carrier regime while keeping
                # (r, b) in unmasked so withheld sites never fall back to the chimeric duplicate template.
                had_single = False
                cell_called = 0
                for sb in range(s0, s1):
                    if float(car_mass_sub[r, sb]) <= single_max:
                        had_single = True
                        sb_lo, sb_hi = int(sub_starts[sb]), int(sub_stops[sb])
                        multi_called = (result[r, sb_lo:sb_hi] >= 0) & (
                            supporters[r, sb_lo:sb_hi] >= max(2.0, float(config.min_support))
                        )
                        sb_calls = blk_calls[r, sb_lo - lo : sb_hi - lo]
                        result[r, sb_lo:sb_hi] = np.where(multi_called, result[r, sb_lo:sb_hi], sb_calls)
                        cell_called += int(np.count_nonzero((~multi_called) & (sb_calls >= 0)))
                if had_single and blk_passed[r]:
                    nondrop_passed[r, b] = True
                    gap_called_alleles += cell_called
                    if cell_called > 0:
                        recovered[r, b] = True
            for r in np.flatnonzero(intact_blk):
                if blk_passed[r]:
                    # Keep established intact single-carrier rows witnessed across selection rounds
                    # without overwriting any multi-carrier site calls released by _refit_sites.
                    fill_mask = (result[r, lo:hi] < 0) & (blk_calls[r] >= 0)
                    result[r, lo:hi] = np.where(fill_mask, blk_calls[r], result[r, lo:hi])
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

    @property
    def cavity_bins(self) -> int:
        """Number of cavity HMM bins (sub-bins when ``site_morgans`` is populated, else blocks)."""
        if self.site_morgans is None or len(self.starts) == 0:
            return int(len(self.starts))
        l_cav = float(GapRefitParameters().cavity_max_bin_morgans)
        return int(len(build_cavity_subbins(self.starts, self.stops, self.site_morgans, max_bin_morgans=l_cav).starts))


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
        fallback = (result < 0) & (template >= 0) & (~masked_sites)
    else:
        # A withheld allele keeps the component's published (completion-filled) call.
        fallback = (result < 0) & (template >= 0)
    result[fallback] = template[fallback]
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
        np.logical_or.at(witnessed, inverse, released[:, lo:hi])
        witnessed &= local >= 0
        depth = np.any(observed[:, lo:hi], axis=1)
        # Assembled founders per distinct local row (``carriers``: per refitted row, its duplicate inference rows).
        multiplicity = np.bincount(inverse, weights=carriers, minlength=len(local)).astype(np.int64)
        if task.search_alleles_reversed:
            local = complement_calls(local)
            posterior_alt = 1.0 - posterior_alt
        proposals.append(
            ContextProposal(
                block=block,
                covered=True,
                calls=np.ascontiguousarray(local),
                posterior_alt=posterior_alt,
                support=local_support,
                unknown_slots=np.where(depth, block_slots, 2).astype(np.int8),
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
    first_positions = np.array([panel.positions[0] for panel in panels])
    last_positions = np.array([panel.positions[-1] for panel in panels])
    tasks, skipped = [], 0
    for index, component in enumerate(components):
        positions = np.asarray(component.positions)
        members = np.flatnonzero((first_positions >= positions[0]) & (last_positions <= positions[-1]))
        if not len(members):
            continue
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
        columns = np.searchsorted(evidence_positions, positions)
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
