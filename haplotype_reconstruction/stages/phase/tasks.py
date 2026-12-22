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
    from ...store.namespace import StoreLocation
    from ..configure import ResolvedConfiguration

import math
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
from ...store.protocol import Derivation, claim
from ..context import StageRun, default_scratch
from ..framework import RecordKey, ResourceRequest, Task, TaskKey, claim_or_load, read_matching_header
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


class _PairCountsAdapter:
    """Zero-copy wrapper around a resident ``PairArray`` so ``counts[np.ix_(rows, sites)]`` avoids 2D argsort."""

    __slots__ = ("_src", "shape", "dtype", "ndim")

    def __init__(self, source: Any) -> None:
        self._src = source
        self.shape = tuple(source.shape)
        self.dtype = source.dtype
        self.ndim = len(self.shape)

    def gather(self, samples: Any, columns: Any) -> np.ndarray:
        return self._src.gather(samples, columns)

    def __getitem__(self, selection: Any) -> np.ndarray:
        if (
            isinstance(selection, tuple)
            and len(selection) == 2
            and isinstance(selection[0], np.ndarray)
            and isinstance(selection[1], np.ndarray)
            and selection[0].ndim == 2
            and selection[0].shape[1] == 1
            and selection[1].ndim == 2
            and selection[1].shape[0] == 1
        ):
            return self._src.gather(selection[0][:, 0], selection[1][0, :])
        return self._src[selection]


def read_state_builder(
    painting: Painting,
    evidence: ContigEvidence,
    file: CheckpointFile,
    evidence_identity: str,
    *,
    painting_identity: str | None = None,
    read_setup: Callable[[], dict | None] | None = None,
    corrected_rows: tuple[int, ...] = (),
) -> Callable[[], ReadEmissionBuilder] | None:
    """Make a lazy contig read builder using the effective parameters published by painting. ``corrected_rows``: QC
    A's corrected samples of ``evidence``, which carry no uniform foreign class (stages.painting.read_state)."""
    if painting.parameters.read_classes == 1:
        return None

    @cache
    def build() -> ReadEmissionBuilder:
        from ...contracts.observations import PairArray
        from ...science.shared.cohort import painting_cohort
        from ..painting.read_state import stage_builder

        cohort = painting_cohort(painting, evidence.positions, evidence.loo_frequencies)
        base = partial(_read_masks, cohort=cohort, allele_misread=painting.allele_misread)
        setup = None if read_setup is None else read_setup()
        counts_src = evidence.counts
        resident = None
        if (
            setup is not None
            and isinstance(counts_src, (np.ndarray, PairArray))
            and counts_src.shape == (len(evidence.sample_ids), len(evidence.positions), 2)
        ):
            counts = _PairCountsAdapter(counts_src) if isinstance(counts_src, PairArray) else counts_src
            resident = counts, evidence.positions
        builder = stage_builder(
            base, file, evidence_identity, cohort, None, painting.parameters, unit_batches=True,
            read_setup=setup, corrected_rows=corrected_rows,
            contamination_weights=getattr(evidence.likelihoods, "contamination_weights", None),
            allele_misread=painting.allele_misread,
            resident=resident,
        )
        # The native kernels run one sample-parallel batch and write the parts once. This saves CPU by
        # removing per-sample Python dispatch and the copy into a second batch.
        builder.map_work = None
        # Phase consumes batches in sequence, so the depth slots can be reused after each projection.
        # Only raw count support is shared with painting. Corrected likelihoods, cohort and donor
        # histories are recomputed here, including for samples with a saved support.
        builder.cache_bytes = 0
        builder.enable_depth_cache()
        if setup is not None and painting_identity is not None and builder.adaptive_offsets:
            from ..painting.records import offset_support

            builder.offset_support = offset_support(file, painting_identity)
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


class _ShardedCalibrationReference:
    """Lazy streamed handle for a sharded ``painting/calibration/reference`` record (O(shard_bytes + N) RAM)."""

    __slots__ = ("offsets", "min_marker", "max_marker", "_file", "_request", "_header")

    def __init__(self, file: Any, request: Any, header: Mapping[str, Any], offsets: np.ndarray) -> None:
        self.offsets = offsets
        self.min_marker = None if header.get("min_marker") is None else int(header["min_marker"])
        self.max_marker = None if header.get("max_marker") is None else int(header["max_marker"])
        self._file = file
        self._request = request
        self._header = header

    def iter_shards(self):
        from ..painting import calibration_records

        return calibration_records.iter_reference_shards(
            self._file,
            self._request.key,
            self._request.identity,
            fields=("coefficients", "markers"),
            header=self._header,
            schema=self._request.schema,
        )

    def _load_field(self, field: str) -> np.ndarray:
        from ..painting import calibration_records

        payload = calibration_records.load_reference_cells(
            self._file,
            self._request.key,
            self._request.identity,
            fields=(field,),
            schema=self._request.schema,
        )
        assert payload is not None
        return payload[field]

    @property
    def coefficients(self) -> np.ndarray:
        return self._load_field("coefficients")

    @property
    def markers(self) -> np.ndarray:
        return self._load_field("markers")


def _calibrated_reference(store, manifest, contig) -> CalibrationReference | _ShardedCalibrationReference | None:
    """Read the painting calibration's saved per-contig reference cell tape (streamed when sharded; None if absent)."""
    from ...contracts.roles import require_schema
    from ...core.errors import InvariantError
    from ...store.protocol import read_items
    from ..painting import calibration_records

    file = store.contig(contig)
    if not file.has(calibration_records.KEYS["reference"]):
        return None
    request = calibration_records.expected(store, manifest, product="reference", contig=contig)
    want = tuple(dict.fromkeys((*calibration_records.REFERENCE_META_FIELDS, "offsets")))
    saved = read_items(file, request.key, request.identity, want)
    if saved is None:
        return None
    hdr = saved.payload
    require_schema(hdr, request.schema)
    if calibration_records.is_sharded_reference(hdr):
        offsets = np.asarray(hdr["offsets"], dtype=np.int64)
        total = int(offsets[-1]) if len(offsets) else 0
        if "total_cells" in hdr and int(hdr["total_cells"]) != total:
            raise InvariantError(
                f"sharded calibration reference total_cells {hdr['total_cells']} disagrees with offsets {total}"
            )
        return _ShardedCalibrationReference(file, request, hdr, offsets)
    payload = calibration_records.load_reference_cells(
        file, request.key, request.identity, fields=("coefficients", "offsets", "markers"), schema=request.schema,
    )
    if payload is None:
        return None
    return CalibrationReference(payload["coefficients"], payload["offsets"], payload["markers"])


def _indexed_reference(store, manifest, contig, scratch):
    """Load each row slab once. Scratch backs the two large arrays without a contig-size RAM copy."""
    from tempfile import TemporaryFile

    ref = _calibrated_reference(store, manifest, contig)
    if ref is None or not len(ref.offsets) or not ref.offsets[-1]:
        return ref
    cursor = np.empty(len(ref.offsets), dtype=np.int64)
    cursor[:-1] = ref.offsets[:-1]
    cursor[-1] = 0
    if isinstance(ref, CalibrationReference):
        return replace(ref, cursor=cursor)
    size = int(ref.offsets[-1])
    scratch.mkdir(parents=True, exist_ok=True)
    # Slabs are stored in sample order. Anonymous files live only as long as their mappings.
    with TemporaryFile(dir=scratch) as coeff, TemporaryFile(dir=scratch) as marker:
        for _, _, _, slab in ref.iter_shards():
            np.asarray(slab["coefficients"], dtype=np.float64).tofile(coeff)
            np.asarray(slab["markers"], dtype=np.int32).tofile(marker)
        coefficients = np.memmap(coeff, mode="r", dtype=np.float64, shape=(size, 4))
        markers = np.memmap(marker, mode="r", dtype=np.int32, shape=(size,))
    return CalibrationReference(coefficients, ref.offsets, markers, cursor)


class _CalibrationReferenceLoader:
    """Lazy, bounded-lifetime loader for painting/calibration/reference (never pinned past its last component)."""

    def __init__(self, load: Callable[[], Any], max_uses: int) -> None:
        self._load = load
        self._max_uses = max(1, int(max_uses))
        self._uses = 0
        self._cached: tuple[Any] | None = None

    def __call__(self) -> Any:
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
    if builder.foreign_read_share:
        # The robust fallback can include every sample. Own transitions, own laws, observations,
        # count ratios and the joint occupancy chain are live alongside the original tape.
        width = classes + 1
        table_bytes += 24 * n_sites  # sparse donor ratios and slots
        table_bytes += n_sites * 8 * (classes**2 + 5 * classes + width**2 + width + 20)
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
    from ...science.painting.read_inputs import _gather_overrides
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
    pi_d = np.require(donor_prior(len(alt_rows), FOREIGN_BACKGROUND_PRIOR), dtype=np.float64, requirements=("C", "W"))
    site_corr = painted.transitions.site_correlation
    first_site, last_site = int(sites_arr[0]), int(sites_arr[-1]) + 1

    def project_batch(start, stop):
        # Keep every temporary, including all fallback copies, scoped to one batch.
        rows = np.arange(start, stop, dtype=np.int64)
        deep = builder._bypassed(rows, first_site, last_site)
        # A deep sample may still need gamma or a foreign donor.
        if not builder._operator_bypass(rows, deep).all():
            samples = slice(start, stop)
            is_override, donor = _gather_overrides(evidence.likelihoods, sites_arr, samples)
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
                bypass_p = builder._operator_bypass(rows, bypass_p)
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
                    gamma_weight = builder.gamma_weights(rows, byp_a)
                    if bool(np.any(gamma_weight)) and counts_a.size > 0:
                        gamma_site = het_gamma_table(
                            counts_a, seen_a, builder.heterozygote[rows], builder.het_inverse,
                            gamma_weight > 0.0, is_override, gamma_weight=gamma_weight,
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
                            kappa_own, r_ref, r_alt, *donor,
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
                gamma_weight = builder.gamma_weights(rows, byp_op)
                if bool(np.any(gamma_weight)) and op_inputs[8].size == 0:
                    op_inputs = (*op_inputs[:8], builder.foreign_counts(rows, sites_arr), *op_inputs[9:])
                tape, initial = site_tape(
                    *op_inputs, het_q=builder.heterozygote[rows], het_inv=builder.het_inverse,
                    apply_gamma=gamma_weight > 0.0, is_override=is_override, gamma_weight=gamma_weight,
                )
                claim_threads()
                project_tape_read_state(emissions[samples], tape, initial, weight, tape[8])

    start = 0
    n_total = len(emissions)
    while start < n_total:
        claimed = max(1, int(claim_threads()))
        requested = min(n_total - start, max(claimed, 16))
        width = _direct_batch_samples(builder, sites_arr, requested, budget=PHASE_READ_STATE_BATCH_BYTES)
        stop = min(n_total, start + width)
        project_batch(start, stop)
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
    validated: bool = False,
) -> PhasedSamples:
    """Check canonical boundaries, then compute every component and assemble a complete contig."""
    from ...core.errors import InvariantError
    from ...engine.cpu import claim_threads, current_budget
    from ...science.phase.component import _EMISSION_ALLOC_BYTES, phase_contig
    from ...science.phase.site_error import adjust_likelihoods, adjust_likelihoods_mixture, fit_site_error
    from ...science.shared.observation import miss_likelihoods, miss_rates
    from ...science.shared.yield_loss import PhaseYieldContext, build_state_yield_table
    from ...science.phase.window import site_windows
    from ...science.shared.cohort import painting_cohort
    from ...store.mapped import discard_pages, scratch_array
    from .parameters import PHASE_RELEASE_BATCH
    from .records import canonical_component_inputs, validate_canonical_inputs

    if not validated:
        validate_canonical_inputs(evidence, painting, refit, edges, genetic_map, identities)
    n_samples_ev = len(evidence.sample_ids)
    windowed = use_windows(n_samples_ev, len(evidence.positions), storage)
    max_comp_emissions = max(
        (
            4 * n_samples_ev * int(c.states.n_states) ** 2 * int(getattr(getattr(c, "bins", None), "n_bins", 0))
            for c in painting.components
        ),
        default=0,
    )
    use_allocate = windowed or (storage == "auto" and max_comp_emissions > _EMISSION_ALLOC_BYTES)
    if use_allocate and root is None:
        raise InvariantError(
            "windowed phase requires a task-owned scratch root"
            if windowed
            else "file-backed phase emissions require a task-owned scratch root"
        )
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

    def allocate(shape: tuple[int, ...], fill: Any, *, dtype: Any) -> np.ndarray:
        return scratch_array(shape, dtype, fill, root=root)

    budget = current_budget()

    def map_work(function: Callable[[T], R], items: Iterable[T]) -> list[R]:
        return budget.thread_map(function, items, label="family-phase independent work")

    # Every changed row must invalidate cached evidence, even for a partial
    # correction. Only the corrected fraction is unavailable to count models.
    correction = _phase_correction_weights(evidence.likelihoods, len(evidence.sample_ids), corrected_rows)
    site_error = None
    site_miss = None
    if read_model is not None and evidence.counts is not None:
        eligible = evidence.founder_weights * (1.0 - correction)
        # both hypotheses under the allele-loss law the rewrite is later read with (refit fr09)
        site_miss, site_miss_factor = miss_rates(evidence.likelihoods, slice(None))
        site_error = fit_site_error(
            painting, evidence.positions, evidence.counts, cohort,
            eligible, read_model, parameters, map_work, miss=site_miss, homozygote_factor=site_miss_factor,
        )
        error, balance = read_model.error_and_heterozygote()
        inverse = read_model.heterozygote_inverse_concentration
    has_any_yield = (
        read_model is not None
        and evidence.counts is not None
        and any(c.yield_sites is not None and len(c.yield_sites) > 0 for c in refit.components)
    )
    if has_any_yield:
        override_w_arr = _dense_override_weights(evidence.likelihoods, len(evidence.positions))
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
        skip_w = np.zeros(len(indices), dtype=np.float64)
        if site_error is not None and site_error.prevalence:
            p_err_all = getattr(site_error, "p_err", None)
            if p_err_all is not None:
                w_se = _smoothstep_arr(p_err_all[abs_cols].sum(axis=1) / 0.5)
            else:
                w_se = (site_error.direction[abs_cols] >= 0).astype(np.float64)
            skip_w = 1.0 - (1.0 - skip_w) * (1.0 - w_se)
        if site_miss is not None:
            miss_abs = np.abs(site_miss[abs_cols])
            if np.any(miss_abs > 0.0):
                # Smoothly attenuate FR10 yield LLR over |site_miss| in [0, 0.25] (aligned with W3B refit; D10-04).
                w_miss = _smoothstep_arr(miss_abs / 0.25)
                skip_w = 1.0 - (1.0 - skip_w) * (1.0 - w_miss)
        if override_w_arr is not None:
            ov_w = override_w_arr[abs_cols]
            if np.any(ov_w > 0.0):
                w_ov = _smoothstep_arr(ov_w / 0.5)
                skip_w = 1.0 - (1.0 - skip_w) * (1.0 - w_ov)
        exclude_mask = skip_w >= 1.0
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
        skip_active = skip_w[table.active_cols]
        if np.any(skip_active > 0.0):
            keep_active = 1.0 - skip_active
            attenuated_rho = np.ascontiguousarray(
                1.0 + (table.state_rho - 1.0) * keep_active[None, :], dtype=np.float64
            )
            table = replace(table, state_rho=attenuated_rho)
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
            corrected=correction,
        )

    def prepare_likelihoods(observations: PhaseObservations, indices: np.ndarray, site_bins: np.ndarray) -> np.ndarray:
        shape = (len(observations.sample_ids), len(indices), 3)
        likelihoods = observations.likelihoods
        if windowed:
            output = scratch_array(shape, np.float32, root=root)
            windows = tuple(site_windows(site_bins))
        else:
            output = np.empty(shape, dtype=np.float32)
            windows = ((0, shape[1]),)
        updates = []
        use_mixture = (
            site_error is not None
            and site_error.prevalence
            and getattr(site_error, "p_err", None) is not None
            and getattr(site_error, "mean_rates", None) is not None
        )
        if use_mixture:
            columns = observations.absolute_site_indices[indices]
            p_err_c = site_error.p_err[columns]
            mean_rates_c = site_error.mean_rates[columns]
            p_tot_c = p_err_c[:, 0] + p_err_c[:, 1]
            for left, right in windows:
                active = left + np.flatnonzero(p_tot_c[left:right] > 1e-12)
                if active.size:
                    sites = columns[active]
                    miss, homozygote_factor = miss_rates(evidence.likelihoods, sites)
                    updates.append((active, sites, p_err_c[active], mean_rates_c[active], miss, homozygote_factor))
        elif site_error is not None and site_error.prevalence:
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
            clean = 1.0 - correction[sample]
            if clean > 0.0:
                for active, sites, param_a, param_b, miss, homozygote_factor in updates:
                    sample_counts = evidence.counts[sample, sites]
                    if use_mixture or clean < 1.0:
                        if use_mixture:
                            probs = param_a if clean == 1.0 else clean * param_a
                            rates = param_b
                        else:
                            # A directed error call is a unit mass on that direction.
                            probs = clean * (param_a[:, None] == np.array([0, 2]))
                            rates = np.column_stack((param_b, param_b))
                        adjust_likelihoods_mixture(
                            output[sample], sample_counts, active, probs, rates,
                            error[sample], balance[sample], inverse,
                            miss=miss, homozygote_factor=homozygote_factor,
                        )
                    else:
                        adjust_likelihoods(
                            output[sample], sample_counts, active, param_a, param_b,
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
            # Each disjoint component is projected once. Prior batches will never be reused.
            builder.cache_bytes = 0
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
            discard_pages=discard_pages if use_allocate else None,
        ),
        allocate=allocate if use_allocate else None,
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
    _claimed: bool = False,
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
        included_contigs_digest=expected.parameters.get("included_contigs_digest"),
    )
    if actual.identity != expected.identity:
        raise InvariantError("phase task inputs differ from its supplied derivation")
    memo = records.PhaseMemo(file, expected, skip_final_component=len(painting.components) <= 1)
    # Keep skip_final_component=False for multi-component contigs because PhaseMemo.save drops (0, "component")
    # unconditionally; phase_contig skips only index == len(inputs) - 1 when _skip_last_component is set.
    setattr(memo, "_skip_last_component", True)

    def _load() -> PhasedSamples:
        saved = records.load(file, expected)
        if saved is None:
            raise InvariantError("completed phase claim has no record")
        mark_complete(file, records.KEY, {records.KEY: expected.identity})
        if Path(memo.file.path).exists():
            memo.remove()
        record_diagnostic(f"{evidence.contig}: family phase reused 0 intermediate units; final record resumed")
        return saved

    def _compute() -> PhasedSamples:
        product = execute_contig(
            evidence, painting, refit, edges, genetic_map, parameters, identities, storage=storage, root=root, memo=memo,
            read_builder=read_builder, corrected_rows=corrected_rows, read_model=read_model,
            read_carry_bp=read_carry_bp, calibration_reference=calibration_reference, validated=True,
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

    if _claimed:
        return _compute()
    return claim_or_load(file, records.KEY, expected.identity, load=_load, compute=_compute)


_PUBLISH_CONTIG_DEFAULT = publish_contig


def _smoothstep_scalar(u: float) -> float:
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * (3.0 - 2.0 * u)


def _smoothstep_arr(x: np.ndarray) -> np.ndarray:
    u = np.clip(x, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _phase_correction_weights(likelihoods: Any, n_samples: int, corrected_rows: tuple[int, ...]) -> np.ndarray:
    """Per-library correction, including through the sparse allele-loss view."""
    weights = getattr(likelihoods, "contamination_weights", None)
    if weights is not None:
        return np.clip(np.asarray(weights, dtype=np.float64), 0.0, 1.0)
    correction = np.zeros(n_samples)
    if corrected_rows:
        correction[np.asarray(corrected_rows, dtype=np.int64)] = 1.0
    return correction


def _dense_override_weights(likelihoods: Any, n_sites: int) -> np.ndarray | None:
    """Resolve sparse or dense site-class override weights on a ``MissedLikelihoods`` view to float64 [n_sites].

    W3B's ``_WeightedMissedLikelihoods`` stores ``override_weights`` parallel to ``override_sites`` (length
    ``len(override_sites)``), whereas dense synthetic fixtures may attach a length-``n_sites`` vector and legacy
    boolean override views omit ``override_weights`` altogether (defaulting to ``1.0`` at valid ``override_sites``).
    """
    from ...science.shared.observation import MissedLikelihoods

    cur = likelihoods
    while cur is not None and not isinstance(cur, MissedLikelihoods):
        cur = getattr(cur, "source", None)
    if cur is None or n_sites <= 0:
        return None
    override_sites = cur.override_sites
    override_weights = getattr(cur, "override_weights", None)
    if override_sites is not None and len(override_sites) > 0:
        sites_arr = np.asarray(override_sites, dtype=np.int64)
        in_bounds = (sites_arr >= 0) & (sites_arr < n_sites)
        if override_weights is not None and len(override_weights) == len(override_sites):
            if not np.any(in_bounds):
                return None
            out = np.zeros(n_sites, dtype=np.float64)
            out[sites_arr[in_bounds]] = np.clip(
                np.asarray(override_weights, dtype=np.float64)[in_bounds], 0.0, 1.0
            )
            return out
        if override_weights is not None and len(override_weights) == n_sites:
            return np.clip(np.asarray(override_weights, dtype=np.float64), 0.0, 1.0)
        if not np.any(in_bounds):
            return None
        out = np.zeros(n_sites, dtype=np.float64)
        out[sites_arr[in_bounds]] = 1.0
        return out
    if override_weights is not None and len(override_weights) == n_sites:
        return np.clip(np.asarray(override_weights, dtype=np.float64), 0.0, 1.0)
    return None


def _resolve_phase_read_model(decisions: Any, fixed_error: float, n_samples: int) -> ReadModelFit:
    """Resolve family phase's read model with smooth shrinkage between fitted and fixed_model (D10-01).

    When ``decisions.applied`` is False or no selected candidate exists, returns ``fixed_model``. When applied,
    smoothly shrinks ``(error_logit, balance_logit, inv_conc, mixing)`` from ``fixed_model`` toward the selected
    fitted model over ``min(fold_observations) in [0, 64]`` using a C^1 cubic smoothstep so sparse/borderline
    contigs transition continuously without snapping discontinuously between fixed and fitted models, while all
    real contigs (``min_fold >= 64``) match the fitted model identically. Strictly 0/1 REF/ALT swap equivariant.
    """
    from ...science.evidence.read_model.fit import fixed_model

    base = fixed_model(fixed_error, n_samples)
    if not getattr(decisions, "applied", False):
        return base
    selected = getattr(decisions, "selected", None)
    candidates = getattr(decisions, "candidates", None)
    if selected is None or not candidates or selected not in candidates:
        return base
    fitted = candidates[selected]
    fold_obs = getattr(decisions, "fold_observations", ())
    if fold_obs:
        n_eff = float(min(int(v) for v in fold_obs))
        w = _smoothstep_scalar(n_eff / 64.0)
    else:
        obs_used = int(getattr(decisions, "observations_used", 0))
        w = _smoothstep_scalar(float(obs_used) / 64.0) if obs_used > 0 else 1.0
    if w <= 0.0:
        return base
    if w >= 1.0:
        return fitted
    err_logit = w * np.asarray(fitted.error_logit, dtype=np.float64) + (1.0 - w) * np.asarray(
        base.error_logit, dtype=np.float64
    )
    bal_logit = w * np.asarray(fitted.balance_logit, dtype=np.float64) + (1.0 - w) * np.asarray(
        base.balance_logit, dtype=np.float64
    )
    mix = w * np.asarray(fitted.mixing, dtype=np.float64) + (1.0 - w) * np.asarray(base.mixing, dtype=np.float64)
    inv_conc = w * float(fitted.heterozygote_inverse_concentration)
    log_conc = None if inv_conc <= 0.0 else float(-math.log(inv_conc))
    return replace(
        fitted,
        error_logit=err_logit,
        balance_logit=bal_logit,
        log_concentration=log_conc,
        mixing=mix,
    )


def _phase_evidence(reader, contig):
    """Open checked counts and GLs together so paired evidence can share their dictionary."""
    from ..evidence import records

    evidence = reader.require(reader.request(records, "evidence", contig, counts=True), contig)
    decisions = required_product(reader, records, "summary", contig).read_model
    fixed_error = reader.manifest["parameters"]["evidence"]["read_model"]["fixed_error"]
    return evidence, _resolve_phase_read_model(decisions, fixed_error, len(evidence.sample_ids))


def _load_phase_inputs(loaders):
    """Decode independent records on the contig share, one codec thread per reader."""
    return threaded_each(lambda load: load(), loaders)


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
    expected, bound = records.expected_with_inputs(store, reader.manifest, product="phase", contig=contig)
    file = store.contig(contig)
    def _fast_resume() -> str:
        from ...engine.records import record_diagnostic
        from ...store.protocol import mark_complete

        if not is_complete(file, {records.BINDING_KEY: expected.identity}):
            records.bind(file, expected)
        if not file.has("complete/" + records.KEY):
            mark_complete(file, records.KEY, {records.KEY: expected.identity})
        memo = records.PhaseMemo(file, expected)
        if Path(memo.file.path).exists():
            memo.remove()
        record_diagnostic(f"{contig}: family phase reused 0 intermediate units; final record resumed")
        return expected.identity

    # Resume before decoding any input: a current saved record needs none of them. Decoding first cost ~2 min per
    # TroMau contig on the final run of a scattered workflow (4.22 release validation). Same branch as publish_contig.
    if read_matching_header(file, records.KEY, expected.identity, schemas=records.PhasedSamplesAdapter.schema) is not None:
        return _fast_resume()

    def _run_body(*, claimed: bool) -> str:
        # Reuse the already-verified refit request and ParentEdges from expected_with_inputs; decode painting once (R-08).
        (evidence, read_model), painting = _load_phase_inputs((
            partial(_phase_evidence, reader, contig),
            partial(required_product, reader, painting_records, "painting", contig),
        ))
        refit_request = bound["refit"]
        edges = bound["edges"]
        if refit_request is None:
            refit_request = reader.request(refit_records, "refit", contig, panels=False)
        if refit_request is None:
            raise SettingsError(f"{contig}: required publication is missing")
        refit = reader.require(replace(refit_request, painting=painting), contig)
        # 4.22 QC A: flagged libraries phased on contamination-corrected likelihoods. The decision is a function of every
        # contig's painting and evidence, which the phase identity binds through the refit's run priors, and the
        # correction's code is in the phase task's code closure
        from ..painting import contamination as contamination_stage

        identities = PhaseInputIdentities(**expected.inputs)
        evidence, corrected_rows = contamination_stage.corrected_evidence_with_rows(
            store, reader.manifest, contig, evidence, evidence_identity=identities.evidence, painting=painting,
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
        phase_root = (default_scratch(Path(root)) if scratch is None else Path(scratch)) / "phase" / json_digest(contig)[:16]
        cal_ref_loader = _CalibrationReferenceLoader(
            partial(_indexed_reference, store, reader.manifest, contig, phase_root), n_active_components
        )
        pub_kwargs: dict[str, Any] = dict(
            read_builder=read_state_builder(
                painting, evidence, file, identities.evidence,
                painting_identity=identities.painting, read_setup=setup_loader, corrected_rows=corrected_rows,
            ),
            corrected_rows=corrected_rows,
            read_model=read_model,
            read_carry_bp=read_carry_bp,
            calibration_reference=cal_ref_loader,
            root=phase_root,
        )
        if claimed:
            pub_kwargs["_claimed"] = True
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
                **pub_kwargs,
            )
        finally:
            cal_ref_loader.clear()
        return expected.identity

    if publish_contig is _PUBLISH_CONTIG_DEFAULT:
        # Acquire non-blocking claim BEFORE decoding large upstream evidence/painting/refit records (F221)
        # so contended duplicate phase tasks fail fast with ClaimBusy instead of decoding all inputs first.
        with claim(file, records.KEY, expected.identity, blocking=False) as needed:
            if not needed:
                return _fast_resume()
            return _run_body(claimed=True)
    return _run_body(claimed=False)


def phase_working_set_bytes(file: CheckpointFile, context: StageRun) -> int:
    """Estimate resident working-set bytes for one contig phase task from checkpoint metadata."""
    from ..painting import calibration_records
    from .records import KEY

    if file.has(KEY):
        return 0
    upstream = 0
    for name in ("evidence", "painting", "founder_refit"):
        info = file.info(name)
        if info is not None:
            upstream += int(info.decoded_bytes)
    ref_key = calibration_records.KEYS["reference"]
    ref_info = file.info(ref_key)
    if ref_info is not None:
        upstream += int(ref_info.decoded_bytes)
        shard_infos = file.infos(f"{ref_key}/shard/")
        if shard_infos:
            # _indexed_reference writes one slab at a time to task-local scratch.
            upstream += max(int(si.decoded_bytes) for si in shard_infos)
    manifest = getattr(context, "manifest", None)
    n_samples = len(manifest.get("sample_ids", ())) if isinstance(manifest, Mapping) else 0
    cores = max(1, int(getattr(context, "cores", 1)))
    active_threads = max(1, min(cores, n_samples)) if n_samples > 0 else cores
    # Conservative K = 30 design ceiling (AGENTS.md §2.5; S = K + 1 labels plus 2 linked-slot states).
    max_founders = 30
    n_states = max_founders + 3
    from ...science.painting.parameters import READ_TABLE_CACHE_BYTES
    from ..painting.records import OFFSET_WORKING_SET_BYTES
    from ..painting.records import SUMMARY as PAINTING_SUMMARY

    # Use actual recorded component shapes where available. Before painting, retain the cold
    # planning envelope. A refined release retains emissions, alpha, beta and posterior arrays.
    peak_terms = 1024 * n_states * n_states
    if file.has(PAINTING_SUMMARY):
        shapes = file.get(PAINTING_SUMMARY, path=("payload",), items=("components",))["components"]
        peak_terms = max((int(s["bins"]) * (int(s["states"]) + 2)**2 for s in shapes), default=peak_terms)
    per_thread_bytes = 5 * peak_terms * 2 * 8
    read_batch = PHASE_READ_STATE_BATCH_BYTES + READ_TABLE_CACHE_BYTES + OFFSET_WORKING_SET_BYTES
    if upstream > 0:
        return upstream + min(upstream, RESIDENT_EVIDENCE_BYTES) + read_batch + active_threads * per_thread_bytes
    if n_samples == 0:
        return 0
    return max(64 << 20, read_batch + n_samples * (256 << 10) + active_threads * per_thread_bytes)


def _probe_phase_working_set_bytes(
    root: str | StoreLocation, contig: str, manifest: Mapping[str, Any] | None, cores: int
) -> int:
    """Re-estimate resident working-set bytes once upstream checkpoints are published."""
    from types import SimpleNamespace

    from ...store.store import CheckpointStore

    store = CheckpointStore(root)
    if manifest is None:
        try:
            manifest = store.manifest("run")
        except Exception:
            manifest = None
    return phase_working_set_bytes(
        store.contig(contig),
        SimpleNamespace(manifest=manifest, cores=cores),  # type: ignore[arg-type]
    )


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
            working_set_bytes=0 if existing else phase_working_set_bytes(file, context),
        ),
        working_set_probe=(
            None
            if existing
            else partial(_probe_phase_working_set_bytes, context.root, key.scope, context.manifest, context.cores)
        ),
    )
