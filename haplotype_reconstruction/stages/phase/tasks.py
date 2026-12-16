"""Declare one family-phase component task with its true upstream record dependencies.

Owns the engine boundary and the explicit storage-route choice, never science.
Components run in contig order. Independent solves, sample releases and hard-cut
release intervals share the task's CPU authority. Memory estimates are diagnostics
and do not choose a reduction order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...contracts.evidence import ReadModelFit
    from ...contracts.genetic_map import GeneticMapSet
    from ...contracts.painting import ComponentPainting
    from ...science.painting.parameters import PaintingParameters
    from ...science.painting.read_decode import ReadEmissions
    from ...science.painting.read_inputs import ReadEmissionBuilder
    from ..configure import ResolvedConfiguration

import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from functools import cache, partial
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from ...core.concurrency import threaded_each
from ...contracts.evidence import ContigEvidence
from ...contracts.genetic_map import ChromosomeGeneticMap
from ...contracts.likelihoods import gather_likelihoods
from ...contracts.painting import Painting
from ...contracts.pedigree import ParentEdges
from ...contracts.phase import PhasedSamples, PhaseInputIdentities, PhaseObservations
from ...contracts.refit import FounderRefit
from ...science.phase.component import PhaseMemo, PhaseWorkspace
from ...science.phase.parameters import PhaseParameters
from ...science.phase.read_emissions import (
    apply_read_matrices,
    project_coherent_read_state,
    project_coherent_read_state_fallback,
    project_tape_read_state,
)
from ...science.phase.switch_refine import CalibrationReference, extract_carry_bp
from ...science.selection.parameters import LANE_WIDTH
from ...store.container import CheckpointFile
from ...store.protocol import Derivation
from ..context import StageRun, default_scratch
from ..framework import RecordKey, ResourceRequest, Task, TaskKey, read_matching_header
from ..inputs.products import required_product, task_inputs
from .boundaries import chromosome_prior_counts

T = TypeVar("T")
R = TypeVar("R")

__all__ = ["execute_contig", "publish_contig", "task"]


RESIDENT_EVIDENCE_BYTES = 8 << 30
# Cap per-contig apply_read_state scratch to 2 GiB so concurrent contigs never burst to 16 GiB x 8 = 128+ GiB (A36-02).
PHASE_READ_STATE_BATCH_BYTES = 2 << 30


def use_elastic_releases(observed_rows: int) -> bool:
    """Reserve elastic sample children for cohorts fitting one SIMD lane block.

    Larger cohorts already supply many independent releases; reusable map workers
    amortise their short calls without per-sample thread admission.
    """
    return observed_rows <= LANE_WIDTH


def use_windows(samples: int, sites: int, storage: str = "auto") -> bool:
    """Select the native capability threshold from decoded dimensions only (FP22)."""
    from ...core.errors import SettingsError

    if storage not in ("auto", "resident", "windowed"):
        raise SettingsError(f"invalid phase storage route {storage!r}")
    return 24 * samples * sites > RESIDENT_EVIDENCE_BYTES if storage == "auto" else storage == "windowed"


def _read_masks(likelihoods, observed, sites, samples, *_args, cohort, robustness_epsilon, allele_misread=0.0, **_kwargs):
    """Supply painting's read builder with its masks, reusing phase's existing scalar scores."""
    from ...science.painting.api import gather_sites, informative_sites, mix_window
    from ...science.shared.cohort import gather_laws
    from ...science.shared.observation import background_likelihoods

    gl, flags = gather_sites(likelihoods, observed, sites, samples)
    mixed = mix_window(gl, background_likelihoods(gl, gather_laws(cohort, sites, samples)),
                       robustness_epsilon, allele_misread)
    return np.empty(0), flags, informative_sites(mixed, flags)


def read_state_builder(
    painting: Painting,
    evidence: ContigEvidence,
    file: CheckpointFile,
    evidence_identity: str,
    *,
    read_setup: Callable[[], dict | None] | None = None,
    corrected_rows: tuple[int, ...] = (),
) -> Callable[[], ReadEmissionBuilder] | None:
    """Make a lazy contig read builder using the effective parameters published by painting. ``corrected_rows``: QC
    A's corrected samples of ``evidence``, which carry no uniform foreign class (stages.painting.read_state)."""
    if painting.parameters.read_classes == 1:
        return None

    @cache
    def build() -> ReadEmissionBuilder:
        from ..painting.read_state import stage_builder

        from ...science.shared.cohort import painting_cohort

        cohort = painting_cohort(painting, evidence.positions, evidence.loo_frequencies)
        base = partial(_read_masks, cohort=cohort, allele_misread=painting.allele_misread)
        builder = stage_builder(
            base, file, evidence_identity, cohort, None, painting.parameters, unit_batches=True,
            read_setup=None if read_setup is None else read_setup(), corrected_rows=corrected_rows,
            allele_misread=painting.allele_misread,
        )
        # The native kernels run one sample-parallel batch and write the parts once. This saves CPU by
        # removing per-sample Python dispatch and the copy into a second batch.
        builder.map_work = None
        # Phase consumes each batch once. Keep the builder's table cache and skip its reusable site-parts cache.
        builder.cache_bytes = 0
        return builder

    return build


def _calibrated_read_setup(store, manifest, contig):
    """Read the fitted library setup bound by the painting's run calibration."""
    from ..painting import calibration_records

    request = calibration_records.expected(store, manifest, product="read_setup", contig=contig)
    payload = read_matching_header(
        store.contig(contig), request.key, request.identity, ("read_setup",), schemas=request.schema
    )
    return None if payload is None else payload.get("read_setup")


def _calibrated_reference(store, manifest, contig) -> CalibrationReference | None:
    """Read the painting calibration's saved per-contig reference cell tape (gracefully None if absent)."""
    from ..painting import calibration_records

    file = store.contig(contig)
    if not file.has(calibration_records.KEYS["reference"]):
        return None
    request = calibration_records.expected(store, manifest, product="reference", contig=contig)
    payload = read_matching_header(
        file, request.key, request.identity, ("coefficients", "offsets", "markers"), schemas=request.schema
    )
    if payload is None:
        return None
    return CalibrationReference(payload["coefficients"], payload["offsets"], payload["markers"])


class _CalibrationReferenceLoader:
    """Lazy, bounded-lifetime loader for painting/calibration/reference (never pinned past its last component)."""

    def __init__(self, load: Callable[[], CalibrationReference | None], max_uses: int) -> None:
        self._load = load
        self._max_uses = max(1, int(max_uses))
        self._uses = 0
        self._cached: tuple[CalibrationReference | None] | None = None

    def __call__(self) -> CalibrationReference | None:
        if self._max_uses <= 1:
            return self._load()
        if self._cached is None:
            self._cached = (self._load(),)
        value = self._cached[0]
        self._uses += 1
        if self._uses >= self._max_uses:
            self._cached = None
        return value

    def clear(self) -> None:
        self._cached = None


def _direct_batch_samples(builder: ReadEmissionBuilder, sites: np.ndarray, requested: int, budget: int) -> int:
    """Matrix-free per-sample working-set cap for direct phase read-state projection (A29-P03).

    Excludes the 5D bin matrices, D5P correction rows, and painting decode history that the direct
    projection kernels never allocate.
    """
    n_sites = len(sites)
    if n_sites == 0:
        return max(1, int(requested))
    classes = 2 * builder.minor + 3
    offsets = builder._max_offsets
    part_bytes = n_sites * ((classes * classes + 5 * classes) * 8 + 4 * 8 + 1)
    span = int(sites[-1]) - int(sites[0]) + 1
    transient = (span * (4 + 5 * offsets + classes * classes) + offsets * offsets) * 8
    table_bytes = n_sites * (max(17 * classes, 4 * classes + 9) + 3) * 8
    per_sample = max(1, int(part_bytes + max(transient, table_bytes)))
    return max(1, min(int(requested), int(budget) // per_sample))


def _apply_read_state_direct(
    builder: ReadEmissionBuilder,
    evidence: ContigEvidence,
    painted: ComponentPainting,
    sites: np.ndarray,
    alt_probability: np.ndarray,
    robustness_epsilon: float,
    allele_misread: float,
    emissions: np.ndarray,
    claim_threads: Callable[[], int],
) -> None:
    """Project painting's read state into phase emissions directly without 5D bin matrices (A29-P03)."""
    from ...core.kernels import bounded_team
    from ...science.painting.emissions import gather_sites, informative_sites, mix_window, read_design_effect
    from ...science.painting.parameters import FOREIGN_BACKGROUND_PRIOR
    from ...science.painting.read_inputs import _override_site_mask
    from ...science.painting.read_operator import (
        _build_site_tables_coherent,
        _compact_codes,
        donor_prior,
        foreign_chain,
        het_gamma_table,
        site_tape,
    )
    from ...science.shared.cohort import gather_laws
    from ...science.shared.observation import background_likelihoods, miss_rates

    bins = painted.bins
    states = painted.states
    if len(sites) == 0 or bins.n_bins == 0 or len(emissions) == 0:
        return

    sites_arr = np.asarray(sites, dtype=np.int64)
    alt_rows = np.vstack([
        np.asarray(alt_probability, dtype=np.float64),
        np.asarray(states.background_frequency, dtype=np.float64)[None, :],
    ])
    alt_T = np.ascontiguousarray(alt_rows.T, dtype=np.float64)
    codes = _compact_codes(alt_rows)
    fill_arr = np.full(len(sites_arr), 0.5, dtype=np.float64)
    if codes.size:
        has_fill = codes[:, :-1] == 2
        any_fill = has_fill.any(axis=1)
        if any_fill.any():
            first_fill = np.argmax(has_fill[any_fill], axis=1)
            fill_arr[any_fill] = alt_T[any_fill, first_fill]

    starts_a = np.require(bins.starts, dtype=np.int64, requirements=("C", "W"))
    stops_a = np.require(bins.stops, dtype=np.int64, requirements=("C", "W"))
    first_a, second_a = np.triu_indices(len(alt_rows))
    first_a = np.require(first_a, dtype=np.int64, requirements=("C", "W"))
    second_a = np.require(second_a, dtype=np.int64, requirements=("C", "W"))
    w_idx = (
        np.arange(len(starts_a), dtype=np.int64)
        if bins.window_index is None
        else np.asarray(bins.window_index, dtype=np.int64)
    )
    pos_sites = builder.positions[sites_arr]
    miss, homozygote_factor = miss_rates(evidence.likelihoods, sites_arr)
    miss_a = (
        np.zeros(len(sites_arr), dtype=np.float64)
        if miss is None
        else np.require(miss, dtype=np.float64, requirements=("C", "W"))
    )
    is_override = _override_site_mask(evidence.likelihoods, sites_arr)
    pi_d = np.require(donor_prior(len(alt_rows), FOREIGN_BACKGROUND_PRIOR), dtype=np.float64, requirements=("C", "W"))
    site_corr = painted.transitions.site_correlation
    first_site, last_site = int(sites_arr[0]), int(sites_arr[-1]) + 1

    start = 0
    n_total = len(emissions)
    while start < n_total:
        claimed = max(1, int(claim_threads()))
        requested = min(n_total - start, max(claimed, 16))
        width = _direct_batch_samples(builder, sites_arr, requested, budget=PHASE_READ_STATE_BATCH_BYTES)
        stop = min(n_total, start + width)
        rows = np.arange(start, stop, dtype=np.int64)
        bypass = builder._bypassed(rows, first_site, last_site)
        if not bypass.all():
            samples = slice(start, stop)
            gl, flags = gather_sites(evidence.likelihoods, evidence.observed, sites_arr, samples)
            gl_a = np.require(gl, dtype=np.float64, requirements=("C", "W"))
            seen_a = np.require(flags, dtype=np.bool_, requirements=("C", "W"))
            bg_gl = np.require(
                background_likelihoods(gl_a, gather_laws(builder.cohort, sites_arr, rows)),
                dtype=np.float64,
                requirements=("C", "W"),
            )
            mixed = mix_window(gl_a, bg_gl, robustness_epsilon, allele_misread)
            inf = informative_sites(mixed, seen_a)
            de = read_design_effect(
                pos_sites, inf, starts_a, stops_a, w_idx, site_corr, builder._sample_carry_bp(rows),
            )
            weight = np.ascontiguousarray(1.0 / de, dtype=np.float64)
            if builder.foreign_read_share:
                bypass_p, trans_own, law_own, class_lik, cond_loss = builder._site_parts_with_loss(rows, sites_arr)
                if not bypass_p.all() and law_own.shape[2] > 1:
                    trans_a = np.require(trans_own, dtype=np.float64, requirements=("C", "W"))
                    law_a = np.require(law_own, dtype=np.float64, requirements=("C", "W"))
                    clik_a = np.require(class_lik, dtype=np.float64, requirements=("C", "W"))
                    loss_a = np.require(cond_loss, dtype=np.float64, requirements=("C", "W"))
                    byp_a = np.require(bypass_p, dtype=np.bool_, requirements=("C", "W"))
                    depth_a = np.require(builder.foreign_depth(rows), dtype=np.float64, requirements=("C", "W"))
                    depth_a[byp_a] = 0.0
                    counts_a = np.require(
                        builder.foreign_counts(rows, sites_arr), dtype=np.float64, requirements=("C", "W"),
                    )
                    surv_raw, _ = builder._foreign_survival(rows, sites_arr)
                    surv_a = np.require(surv_raw, dtype=np.float64, requirements=("C", "W"))
                    err_a = np.require(builder.error_rate[rows], dtype=np.float64, requirements=("C", "W"))
                    apply_gamma = builder._apply_gamma_mask(rows, byp_a)
                    if bool(np.any(apply_gamma)) and counts_a.size > 0:
                        gamma_site = het_gamma_table(
                            counts_a, seen_a, builder.heterozygote[rows], builder.het_inverse,
                            apply_gamma, is_override,
                        )
                    else:
                        gamma_site = np.empty((0, 0), dtype=np.float64)
                    n_own = law_a.shape[2]
                    kappa_own = np.empty((len(rows), len(sites_arr), 4, n_own), dtype=np.float64)
                    r_ref = np.empty((len(rows), len(sites_arr), 4), dtype=np.float64)
                    r_alt = np.empty((len(rows), len(sites_arr), 4), dtype=np.float64)
                    with bounded_team(len(rows)):
                        _build_site_tables_coherent(
                            clik_a, law_a, seen_a, counts_a, err_a, loss_a, byp_a, gl_a, miss_a,
                            float(homozygote_factor), float(builder.allele_misread), gamma_site,
                            kappa_own, r_ref, r_alt,
                        )
                    claim_threads()
                    fallback = project_coherent_read_state(
                        emissions[samples], starts_a, stops_a, first_a, second_a, codes, alt_T, fill_arr,
                        trans_a, law_a, kappa_own, r_ref, r_alt, loss_a, seen_a, gl_a, bg_gl,
                        robustness_epsilon, builder.allele_misread, surv_a, depth_a, byp_a, weight, pi_d,
                        miss=miss_a,
                    )
                    if bool(fallback.any()):
                        fb_idx = np.require(np.flatnonzero(fallback), dtype=np.int64, requirements=("C", "W"))
                        trans_fb = np.ascontiguousarray(trans_a[:, fb_idx])
                        law_fb = np.ascontiguousarray(law_a[:, fb_idx])
                        surv_fb = np.ascontiguousarray(surv_a[fb_idx])
                        depth_fb = np.ascontiguousarray(depth_a[fb_idx])
                        chain_trans_fb, chain_law_fb = foreign_chain(trans_fb, law_fb, surv_fb, depth_fb)
                        entry = max(0, int(starts_a[0]) - 1)
                        init_fb = np.require(chain_law_fb[entry].copy(), dtype=np.float64, requirements=("C", "W"))
                        project_coherent_read_state_fallback(
                            emissions[samples], fb_idx, starts_a, stops_a, first_a, second_a, alt_T,
                            trans_fb, law_fb, chain_trans_fb,
                            np.ascontiguousarray(kappa_own[fb_idx]),
                            np.ascontiguousarray(r_ref[fb_idx]),
                            np.ascontiguousarray(r_alt[fb_idx]),
                            np.ascontiguousarray(loss_a[fb_idx]),
                            np.ascontiguousarray(seen_a[fb_idx]),
                            np.ascontiguousarray(gl_a[fb_idx]),
                            np.ascontiguousarray(bg_gl[fb_idx]),
                            robustness_epsilon, builder.allele_misread, surv_fb, depth_fb,
                            init_fb, np.ascontiguousarray(weight[fb_idx]), pi_d,
                            miss=miss_a,
                        )
            else:
                op_inputs = builder._operator_inputs(
                    rows, sites_arr, gl_a, seen_a, alt_rows, robustness_epsilon, starts_a, stops_a,
                    miss_a, homozygote_factor,
                )
                byp_op = op_inputs[12]
                apply_gamma = builder._apply_gamma_mask(rows, byp_op)
                if bool(np.any(apply_gamma)) and op_inputs[8].size == 0:
                    op_inputs = (*op_inputs[:8], builder.foreign_counts(rows, sites_arr), *op_inputs[9:])
                tape, initial = site_tape(
                    *op_inputs, het_q=builder.heterozygote[rows], het_inv=builder.het_inverse,
                    apply_gamma=apply_gamma, is_override=is_override,
                )
                claim_threads()
                project_tape_read_state(emissions[samples], tape, initial, weight, tape[8])
        start = stop
    claim_threads()


def _build_read_matrices(
    builder: ReadEmissionBuilder,
    evidence: ContigEvidence,
    painted: ComponentPainting,
    sites: np.ndarray,
    samples: slice,
    alt_probability: np.ndarray,
    parameters: PaintingParameters,
    robustness_epsilon: float,
) -> ReadEmissions:
    """Build once at painting's effective share and the component's confidence strength."""
    bins = painted.bins
    read, _, _ = builder(
        evidence.likelihoods, evidence.observed, sites, samples, alt_probability,
        painted.states.background_frequency, bins.starts, bins.stops, parameters,
        robustness_epsilon=robustness_epsilon, site_correlation=painted.transitions.site_correlation,
        window_index=bins.window_index,
    )
    return read


def execute_contig(
    evidence: ContigEvidence,
    painting: Painting,
    refit: FounderRefit,
    edges: ParentEdges,
    genetic_map: ChromosomeGeneticMap,
    parameters: PhaseParameters,
    identities: PhaseInputIdentities,
    *,
    storage: str = "auto",
    root: str | Path | None = None,
    memo: PhaseMemo | None = None,
    read_builder: Callable[[], ReadEmissionBuilder] | None = None,
    corrected_rows: tuple[int, ...] = (),
    read_model: ReadModelFit | None = None,
    read_carry_bp: np.ndarray | None = None,
    calibration_reference: CalibrationReference | Callable[[], CalibrationReference | None] | None = None,
) -> PhasedSamples:
    """Check canonical boundaries, then compute every component and assemble a complete contig."""
    from ...core.errors import InvariantError
    from ...engine.cpu import claim_threads, current_budget
    from ...science.phase.component import phase_contig
    from ...science.phase.site_error import adjust_likelihoods, fit_site_error
    from ...science.shared.observation import MissedLikelihoods, miss_likelihoods, miss_rates
    from ...science.shared.yield_loss import PhaseYieldContext, build_state_yield_table
    from ...science.phase.window import site_windows
    from ...science.shared.cohort import painting_cohort
    from ...store.mapped import discard_pages, mapped_array
    from .parameters import PHASE_RELEASE_BATCH
    from .records import canonical_component_inputs, validate_canonical_inputs

    validate_canonical_inputs(evidence, painting, refit, edges, genetic_map, identities)
    windowed = use_windows(len(evidence.sample_ids), len(evidence.positions), storage)
    if windowed and root is None:
        raise InvariantError("windowed phase requires a task-owned scratch root")
    cohort = painting_cohort(painting, evidence.positions, evidence.loo_frequencies)
    prior_counts = chromosome_prior_counts([c.inference for c in refit.components])
    components = tuple(
        canonical_component_inputs(
            evidence,
            painting,
            refit,
            edges,
            genetic_map,
            parameters,
            component=index,
            identities=identities,
            cohort=cohort,
            validated=True,
            prior_counts=prior_counts,
        )
        for index in range(len(painting.components))
    )

    def allocate(shape: tuple[int, ...], fill: int, *, dtype: Any) -> np.ndarray:
        return mapped_array(shape, dtype, fill, root=root)

    budget = current_budget()

    def map_work(function: Callable[[T], R], items: Iterable[T]) -> list[R]:
        return budget.thread_map(function, items, label="family-phase independent work")

    site_error = None
    site_miss = None
    if read_model is not None and evidence.counts is not None:
        eligible = ~evidence.founder_excluded
        eligible[list(corrected_rows)] = False
        # both hypotheses under the allele-loss law the rewrite is later read with (refit fr09)
        site_miss, site_miss_factor = miss_rates(evidence.likelihoods, slice(None))
        site_error = fit_site_error(
            painting, evidence.positions, evidence.counts, cohort,
            eligible, read_model, parameters, map_work, miss=site_miss, homozygote_factor=site_miss_factor,
        )
        error, balance = read_model.error_and_heterozygote()
        inverse = read_model.heterozygote_inverse_concentration
    corrected = frozenset(corrected_rows)
    has_any_yield = (
        read_model is not None
        and evidence.counts is not None
        and any(c.yield_sites is not None and len(c.yield_sites) > 0 for c in refit.components)
    )
    if has_any_yield:
        corrected_mask = np.zeros(len(evidence.sample_ids), dtype=np.bool_)
        if corrected_rows:
            corrected_mask[np.asarray(corrected_rows, dtype=np.int64)] = True
        override_sites = (
            evidence.likelihoods.override_sites
            if isinstance(evidence.likelihoods, MissedLikelihoods)
            else None
        )
        override_sorted = (
            override_sites is not None
            and len(override_sites) > 0
            and bool(np.all(override_sites[1:] >= override_sites[:-1]))
        )
        yield_comp_count = sum(1 for c in refit.components if c.yield_sites is not None and len(c.yield_sites) > 0)
        yield_lock = threading.Lock()
        yield_union: tuple[np.ndarray, np.ndarray] | None = None
        yield_union_built = False

    def prepare_yield(
        component: int,
        observations: PhaseObservations,
        indices: np.ndarray,
        panel_columns: np.ndarray,
    ) -> PhaseYieldContext | None:
        nonlocal yield_union, yield_union_built
        comp_refit = refit.components[component]
        if (
            comp_refit.yield_sites is None
            or comp_refit.yield_rho is None
            or len(comp_refit.yield_sites) == 0
            or len(indices) == 0
        ):
            return None
        abs_cols = observations.absolute_site_indices[indices]
        exclude_mask = np.zeros(len(indices), dtype=np.bool_)
        if site_error is not None and site_error.prevalence:
            exclude_mask |= site_error.direction[abs_cols] >= 0
        if site_miss is not None and np.any(site_miss[abs_cols] != 0.0):
            exclude_mask |= site_miss[abs_cols] != 0.0
        if override_sites is not None and len(override_sites):
            if override_sorted:
                pos = np.searchsorted(override_sites, abs_cols)
                exclude_mask |= (pos < len(override_sites)) & (
                    override_sites[np.minimum(pos, len(override_sites) - 1)] == abs_cols
                )
            else:
                exclude_mask |= np.isin(abs_cols, override_sites)
        states = painting.components[component].states
        table = build_state_yield_table(
            comp_refit.yield_sites,
            comp_refit.yield_rho,
            panel_columns,
            states.classes,
            states.n_states,
            exclude_mask=exclude_mask,
        )
        if table is None:
            return None
        abs_active = abs_cols[table.active_cols]
        counts_src = evidence.counts
        assert counts_src is not None
        if hasattr(counts_src, "gather"):
            counts_active: np.ndarray | None = None
            if yield_comp_count > 1 and len(abs_active) > 0:
                with yield_lock:
                    if not yield_union_built:
                        all_parts = [
                            cp.panel.site_indices()[cr.yield_sites]
                            for cr, cp in zip(refit.components, painting.components, strict=True)
                            if cr.yield_sites is not None and len(cr.yield_sites) > 0 and cp.panel is not None
                        ]
                        if len(all_parts) == yield_comp_count:
                            union_cols = np.unique(np.concatenate(all_parts))
                            if len(union_cols) > 0:
                                yield_union = (
                                    union_cols,
                                    np.asarray(counts_src.gather(slice(None), union_cols), dtype=np.int32),
                                )
                        yield_union_built = True
                if yield_union is not None:
                    union_cols, union_counts = yield_union
                    pos = np.searchsorted(union_cols, abs_active)
                    if np.all(pos < len(union_cols)) and np.array_equal(union_cols[pos], abs_active):
                        counts_active = np.ascontiguousarray(union_counts[:, pos], dtype=np.int32)
            if counts_active is None:
                counts_active = np.asarray(counts_src.gather(slice(None), abs_active), dtype=np.int32)
        else:
            counts_active = np.asarray(counts_src[:, abs_active], dtype=np.int32)
        return PhaseYieldContext(
            table=table,
            counts_active=counts_active,
            error=np.asarray(error, dtype=np.float64),
            het=np.asarray(balance, dtype=np.float64),
            inverse=float(inverse),
            corrected=corrected_mask,
        )

    def prepare_likelihoods(observations: PhaseObservations, indices: np.ndarray, site_bins: np.ndarray) -> np.ndarray:
        shape = (len(observations.sample_ids), len(indices), 3)
        likelihoods = observations.likelihoods
        if windowed:
            output = mapped_array(shape, np.float32, root=root)
            windows = tuple(site_windows(site_bins))
        else:
            output = np.empty(shape, dtype=np.float32)
            windows = ((0, shape[1]),)
        updates = []
        if site_error is not None and site_error.prevalence:
            columns = observations.absolute_site_indices[indices]
            direction = site_error.direction[columns]
            for left, right in windows:
                active = left + np.flatnonzero(direction[left:right] >= 0)
                if active.size:
                    sites = columns[active]
                    # the rewritten raw likelihoods pass the observation law's allele-loss channel again (4.34)
                    miss, homozygote_factor = miss_rates(evidence.likelihoods, sites)
                    updates.append((active, sites, direction[active], site_error.rate[sites], miss, homozygote_factor))

        # Stream lazy coded/missed likelihood slices in bounded chunks (< PARALLEL_GATHER_CELLS) so
        # each worker thread uses <200 KiB transient float64 scratch and never nests Numba parallel teams.
        copy_chunk = 8192

        def row(sample: int) -> None:
            if isinstance(likelihoods, np.ndarray):
                for left, right in windows:
                    output[sample, left:right] = likelihoods[sample, indices[left:right]]
            else:
                sample_slice = slice(sample, sample + 1)
                for left, right in windows:
                    for lo in range(left, right, copy_chunk):
                        hi = min(right, lo + copy_chunk)
                        output[sample, lo:hi] = gather_likelihoods(likelihoods, indices[lo:hi], sample_slice)[0]
            if sample not in corrected:
                for active, sites, direction, rate, miss, homozygote_factor in updates:
                    sample_counts = evidence.counts[sample, sites]
                    adjust_likelihoods(
                        output[sample], sample_counts, active, direction, rate,
                        error[sample], balance[sample], inverse,
                    )
                    if np.any(miss != 0.0):
                        rewritten = (sample_counts > 0).any(axis=1)  # adjust_likelihoods' cells
                        cells = active[rewritten]
                        output[sample, cells] = miss_likelihoods(output[sample, cells], miss[rewritten],
                                                                 homozygote_factor)
            if windowed:
                discard_pages(output[sample])

        budget.thread_map(row, range(shape[0]), label="family-phase likelihood rows")
        return output

    def concurrent(functions: list[Callable[[Callable[..., list[Any]]], R]]) -> list[R]:
        """Each function(map) on a live share; map runs its independent blocks or
        hard-cut release intervals with one thread each. Return results in order."""

        def on_share(function: Callable[[Callable[..., list[Any]]], R]) -> Callable[[Any], R]:
            def run(share: Any) -> R:
                return function(lambda work, items: share.thread_map(work, items, label="family-phase child work"))

            return run

        results: list[Any] = [None] * len(functions)
        for index, value in budget.concurrent([on_share(f) for f in functions], label="family-phase children"):
            results[index] = value
        return results

    def apply_read_state(component: int, emissions: np.ndarray) -> None:
        from ...science.painting.read_inputs import ReadEmissionBuilder

        assert read_builder is not None
        builder = read_builder()
        painted = painting.components[component]
        states, bins = painted.states, painted.bins
        sites = np.searchsorted(evidence.positions, states.positions)
        alt_probability = states.alt_probability()
        if isinstance(builder, ReadEmissionBuilder):
            _apply_read_state_direct(
                builder, evidence, painted, sites, alt_probability,
                painting.robustness_epsilon, painting.allele_misread, emissions, claim_threads,
            )
            return
        start = 0
        while start < len(emissions):
            # Cap each read-state batch to live claimed threads and PHASE_READ_STATE_BATCH_BYTES (A36-02).
            claimed = max(1, int(claim_threads()))
            requested = min(len(emissions) - start, claimed)
            width = max(
                1,
                int(
                    builder.batch_samples(
                        sites, states.n_states, bins.n_bins, False, requested, budget=PHASE_READ_STATE_BATCH_BYTES,
                    )
                ),
            )
            stop = min(len(emissions), start + width)
            samples = slice(start, stop)
            bypass = builder._bypassed(np.arange(start, stop), int(sites[0]), int(sites[-1]) + 1)
            if not bypass.all():
                read = _build_read_matrices(
                    builder, evidence, painted, sites, samples, alt_probability, painting.parameters,
                    painting.robustness_epsilon,
                )
                claim_threads()
                apply_read_matrices(emissions[samples], read, bypass)
                del read
            start = stop
        claim_threads()

    claim_threads()
    return phase_contig(
        evidence.contig,
        evidence.sample_ids,
        evidence.positions,
        components,
        parameters,
        edges,
        PhaseWorkspace(
            windowed=windowed,
            scores=False,
            memo=memo,
            release_batch=PHASE_RELEASE_BATCH,
            prepare_likelihoods=prepare_likelihoods,
            map_work=map_work,
            apply_read_state=apply_read_state if read_builder is not None else None,
            corrected_rows=corrected_rows,
            concurrent=concurrent,
            concurrent_releases=concurrent if use_elastic_releases(evidence.observed.shape[0]) else None,
            read_carry_bp=read_carry_bp,
            calibration_reference=calibration_reference,
            prepare_yield=prepare_yield if has_any_yield else None,
        ),
        allocate=allocate if windowed else None,
    )


def publish_contig(
    file: CheckpointFile,
    evidence: ContigEvidence,
    painting: Painting,
    refit: FounderRefit,
    edges: ParentEdges,
    genetic_map: ChromosomeGeneticMap,
    parameters: PhaseParameters,
    identities: PhaseInputIdentities,
    expected: Derivation,
    *,
    read_builder: Callable[[], ReadEmissionBuilder] | None = None,
    corrected_rows: tuple[int, ...] = (),
    read_model: ReadModelFit | None = None,
    read_carry_bp: np.ndarray | None = None,
    calibration_reference: CalibrationReference | Callable[[], CalibrationReference | None] | None = None,
    storage: str = "auto",
    root: str | Path | None = None,
) -> PhasedSamples:
    """Validate external identities before resume; write completion after all scientific records."""
    from ...core.errors import InvariantError
    from ...engine.records import record_diagnostic
    from ...store.protocol import mark_complete
    from . import records

    records.validate_canonical_inputs(evidence, painting, refit, edges, genetic_map, identities)
    actual = records.derivation(
        evidence.contig,
        evidence.sample_ids,
        identities,
        parameters,
        reverse=expected.tie_reverse,
        code=expected.code,
        policy=expected.numerical_policy,
        included_contigs=expected.parameters.get("included_contigs", ()),
    )
    if actual.identity != expected.identity:
        raise InvariantError("phase task inputs differ from its supplied derivation")
    memo = records.PhaseMemo(file, expected, skip_final_component=len(painting.components) <= 1)
    saved = records.load(file, expected)
    if saved is not None:
        mark_complete(file, records.KEY, {records.KEY: expected.identity})
        memo.remove()
        record_diagnostic(f"{evidence.contig}: family phase reused 0 intermediate units; final record resumed")
        return saved
    product = execute_contig(
        evidence, painting, refit, edges, genetic_map, parameters, identities, storage=storage, root=root, memo=memo,
        read_builder=read_builder, corrected_rows=corrected_rows, read_model=read_model,
        read_carry_bp=read_carry_bp, calibration_reference=calibration_reference,
    )
    records.write(file, expected, product)
    # Header + schema readability check without re-decoding full PhasedSamples arrays into RAM (B-225)
    # before publishing completion.
    if read_matching_header(file, records.KEY, expected.identity, schemas=records.PhasedSamplesAdapter.schema) is None:
        raise InvariantError("completed phase record is not readable")
    mark_complete(file, records.KEY, {records.KEY: expected.identity})
    memo.remove()
    record_diagnostic(f"{evidence.contig}: family phase reused {memo.reused} intermediate units")
    return product


def _phase_evidence(reader, contig):
    """Open checked counts and GLs together so paired evidence can share their dictionary."""
    from ...science.evidence.read_model.fit import fixed_model
    from ..evidence import records

    evidence = reader.require(reader.request(records, "evidence", contig, counts=True), contig)
    decisions = required_product(reader, records, "summary", contig).read_model
    if decisions.applied:
        return evidence, decisions.candidates[decisions.selected]
    fixed_error = reader.manifest["parameters"]["evidence"]["read_model"]["fixed_error"]
    return evidence, fixed_model(fixed_error, len(evidence.sample_ids))


def _load_phase_inputs(loaders):
    """Decode independent records on the contig share, one codec thread per reader."""
    return threaded_each(lambda load: load(), loaders)


def _load_pedigree_edges(reader, store) -> ParentEdges:
    """Selectively decode only ParentEdges from the checked pedigree publication (R-08)."""
    from ...contracts.payload import from_payload
    from ...core.errors import InvariantError, SettingsError
    from ..pedigree import records as pedigree_records

    request = reader.request(pedigree_records, "pedigree", None)
    payload = None if request is None else read_matching_header(
        store.run, request.key, request.identity, ("edges",), schemas=request.schema
    )
    if payload is None or "edges" not in payload:
        raise SettingsError("None: required publication is missing")
    edges = from_payload(ParentEdges, payload["edges"])
    if not isinstance(edges, ParentEdges):
        raise InvariantError("phase upstream reader did not return the parent-edges contract")
    return edges


def run(root: str, contig: str, resolved: ResolvedConfiguration, maps: GeneticMapSet, scratch: str | None) -> str:
    """Bind the canonical typed upstream products to family phase's complete-contig publisher."""
    from ...contracts.phase import PhaseInputIdentities
    from ...core.digest import json_digest
    from ...core.errors import SettingsError
    from ...store.protocol import is_complete
    from ..painting import records as painting_records
    from ..refit import records as refit_records
    from ..relatedness.working_map import working_maps
    from . import records

    reader, store = task_inputs(root)
    expected = records.expected(store, reader.manifest, product="phase", contig=contig)
    file = store.contig(contig)
    # Resume before decoding any input: a current saved record needs none of them. Decoding first cost ~2 min per
    # TroMau contig on the final run of a scattered workflow (4.22 release validation). Same branch as publish_contig.
    if read_matching_header(file, records.KEY, expected.identity, schemas=records.PhasedSamplesAdapter.schema) is not None:
        from ...engine.records import record_diagnostic
        from ...store.protocol import mark_complete

        if not is_complete(file, {records.BINDING_KEY: expected.identity}):
            records.bind(file, expected)
        if not file.has("complete/" + records.KEY):
            mark_complete(file, records.KEY, {records.KEY: expected.identity})
        records.PhaseMemo(file, expected).remove()
        record_diagnostic(f"{contig}: family phase reused 0 intermediate units; final record resumed")
        return expected.identity
    # Decode painting once (attaching it to refit) and read only ParentEdges from pedigree (R-08).
    (evidence, read_model), painting, refit_request, edges = _load_phase_inputs((
        partial(_phase_evidence, reader, contig),
        partial(required_product, reader, painting_records, "painting", contig),
        partial(reader.request, refit_records, "refit", contig, panels=False),
        partial(_load_pedigree_edges, reader, store),
    ))
    if refit_request is None:
        raise SettingsError(f"{contig}: required publication is missing")
    refit = reader.require(replace(refit_request, painting=painting), contig)
    # 4.22 QC A: flagged libraries phased on contamination-corrected likelihoods. The decision is a function of every
    # contig's painting and evidence, which the phase identity binds through the refit's run priors, and the
    # correction's code is in the phase task's code closure
    from ..painting import contamination as contamination_stage

    identities = PhaseInputIdentities(**expected.inputs)
    evidence, corrected_rows = contamination_stage.corrected_evidence_with_rows(
        store, reader.manifest, contig, evidence, evidence_identity=identities.evidence,
    )
    # 4.34 / 4.38: the observation law from the refit on (gated conversion/misfit overrides + allele-loss channel)
    evidence = refit_records.missed_evidence(
        store, reader.manifest, contig, evidence,
        corrected_rows=corrected_rows, painting=painting, read_model=read_model,
    )
    setup_loader = (
        cache(partial(_calibrated_read_setup, store, reader.manifest, contig))
        if painting.parameters.read_classes > 1
        else None
    )
    read_carry_bp = (
        extract_carry_bp(setup_loader(), len(evidence.sample_ids))
        if setup_loader is not None
        else None
    )
    n_active_components = sum(1 for c in painting.components if len(c.bins.edges) > 1)
    cal_ref_loader = _CalibrationReferenceLoader(
        partial(_calibrated_reference, store, reader.manifest, contig), n_active_components
    )
    try:
        publish_contig(
            file,
            evidence,
            painting,
            refit,
            edges,
            working_maps(store, reader.manifest, maps).for_contig(contig),
            resolved.parameters.family_phase,
            identities,
            expected,
            read_builder=read_state_builder(
                painting, evidence, file, identities.evidence,
                read_setup=setup_loader, corrected_rows=corrected_rows,
            ),
            corrected_rows=corrected_rows,
            read_model=read_model,
            read_carry_bp=read_carry_bp,
            calibration_reference=cal_ref_loader,
            root=default_scratch(Path(root)) / "phase" / json_digest(contig)[:16]
            if scratch is None
            else Path(scratch) / "phase" / json_digest(contig)[:16],
        )
    finally:
        cal_ref_loader.clear()
    return expected.identity


def phase_working_set_bytes(file: CheckpointFile, context: StageRun) -> int:
    """Estimate resident working-set bytes for one contig phase task from O(1) metadata."""
    from .records import KEY

    if file.has(KEY):
        return 0
    upstream = 0
    for name in ("evidence", "painting", "founder_refit", "painting/calibration/reference"):
        info = file.info(name)
        if info is not None:
            upstream += int(info.decoded_bytes)
    manifest = getattr(context, "manifest", None)
    n_samples = len(manifest.get("sample_ids", ())) if isinstance(manifest, Mapping) else 0
    cores = max(1, int(getattr(context, "cores", 1)))
    active_threads = max(1, min(cores, n_samples)) if n_samples > 0 else cores
    # Conservative K = 30 design ceiling (AGENTS.md §2.5; S = K + 1 labels plus 2 linked-slot states).
    max_founders = 30
    n_states = max_founders + 3
    # Compact factorized per-thread release messages (em + alpha + beta_cur/beta + compact T0/T1) for ~1024 bins.
    per_thread_bytes = 3 * 1024 * n_states * n_states * 2 * 8
    read_batch = PHASE_READ_STATE_BATCH_BYTES
    if upstream > 0:
        return upstream + min(upstream, RESIDENT_EVIDENCE_BYTES) + read_batch + active_threads * per_thread_bytes
    if n_samples == 0:
        return 0
    return max(64 << 20, read_batch + n_samples * (256 << 10) + active_threads * per_thread_bytes)


def task(key: TaskKey, context: StageRun) -> Task:
    """Declare the production complete-contig phase publisher."""
    from ...store.store import CheckpointStore
    from .records import KEY

    file = CheckpointStore(context.root).contig(key.scope)
    existing = file.has(KEY)
    return Task(
        key,
        run,
        (context.root, key.scope, context.resolved, context.maps, context.scratch),
        outputs=(RecordKey(key.scope, KEY),),
        resources=ResourceRequest(
            1,
            1 if existing else context.cores,
            working_set_bytes=phase_working_set_bytes(file, context),
        ),
    )
