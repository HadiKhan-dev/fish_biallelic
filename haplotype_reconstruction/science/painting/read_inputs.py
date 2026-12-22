"""Read-state emission builder for the painting (PaintingParameters.read_classes > 1).

Wraps the stage's emission builder: for a batch of samples and a component's selected sites it returns, in place of
the tempered label emissions, a ReadEmissions (painting.read_decode) carrying them together with the read matrices of
every unordered label pair and bin (painting.read_operator), built from

- the samples' REF/ALT counts over the evidence grid spanning the selected sites (all called sites: the read state is
  carried through unselected sites by composing their operators; their alleles are not used);
- each sample's library's read survival and loss (science.shared.reads.fit_survival) and each sample's covering depth
  per homologue (its mean called depth / 2 / (1 - loss));
- each sample's per-read other-allele rate (the evidence read model's fitted error rate);
- the raw genotype likelihoods, the contig's cohort genotype law and outlier rate (the factor's GL anchor and outlier
  branch) and the bins' design-effect weights (the factor's tempering, R ** w, at the path strength and, when it
  differs, the confidence strength).

Both divisors are fixed settings (read_calibration: PaintingParameters.path_divisor and confidence_divisor). The base
builder serves label continuity's scalar part emissions (``parts``). The stage (stages.painting.read_state) reads
the contig's inputs and builds this builder."""

from __future__ import annotations

import heapq
import math
from collections import OrderedDict
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from numba import prange

from ...core.concurrency import threaded_each
from ...core.digest import array_digest
from ...core.kernels import bounded_team, kernel
from ..shared import reads
from ..shared.cohort import gather_laws
from ..shared.observation import MissedLikelihoods, background_likelihoods, miss_rates
from .emissions import (
    _bin_informative_counts,
    contig_columns,
    gather_sites,
    read_design_effect,
    sharing_weight,
    window_design,
    window_design_effect,
)
from .parameters import (
    FOREIGN_BACKGROUND_PRIOR,
    READ_STATE_BATCH_BYTES,
    READ_STATE_CACHE_BYTES,
    READ_TABLE_CACHE_BYTES,
)
from .read_chain import working_set_bytes
from .read_decode import ReadEmissions
from .read_factor import full_swap_classes
from .read_operator import (
    ALLELE_FACTOR_ROWS,
    bin_matrices,
    coherent_bin_matrices,
    coherent_site_tables,
    foreign_chain,
    site_tape,
)

if TYPE_CHECKING:
    from .parameters import ReadStateParameters

__all__ = ["split_minor", "design_weights", "ReadEmissionBuilder", "UNIT_MINOR"]

# Bound the derived _deep_rows cache (AUDIT-06:163); misses recompute identically from self.counts.
_DEEP_CACHE_BYTES = 16 << 20

# The split-class parameter of a batch carried with one class (2 minor + 3 = 1): read_factor.swap_classes(-1) is the
# identity on that class.
UNIT_MINOR = -1


# Sites per work item of the parallel count gather (dimension-only scheduling: no effect on any value).
COUNT_BLOCK_SITES = 4096


@kernel(overloads="i32[3]:?, i64[1]*2, f64[3]", cache=True, parallel=True, nogil=True)
def _gather_counts(counts, rows, sites, out):
    """out[i, j] = float64(counts[rows[i], sites[j]]) in parallel over samples and site blocks."""
    n, m, width = out.shape
    blocks = (m + COUNT_BLOCK_SITES - 1) // COUNT_BLOCK_SITES
    for task in prange(n * blocks):
        i, block = task // blocks, task % blocks
        r = rows[i]
        for j in range(block * COUNT_BLOCK_SITES, min(m, (block + 1) * COUNT_BLOCK_SITES)):
            t = sites[j]
            for k in range(width):
                out[i, j, k] = np.float64(counts[r, t, k])


def _unit_read_emissions(raw, n_named: int, n_samples: int, n_bins: int, *,
                         confidence_ratio=None, label_ratio=None) -> ReadEmissions:
    """Bypassed single-class ReadEmissions (unit matrices, zero log scales, class law 1)."""
    n_pairs = (n_named + 1) * (n_named + 2) // 2
    return ReadEmissions(
        raw, np.ones((n_samples, n_pairs, n_bins, 1, 1), dtype=np.float32),
        np.zeros((n_samples, n_pairs, n_bins)), np.ones((n_samples, 1)), UNIT_MINOR,
        bypass=np.ones(n_samples, dtype=np.bool_),
        confidence_ratio=confidence_ratio, label_ratio=label_ratio,
    )


def _blank_chain(n_sites: int, n_rows: int, n_classes: int):
    composed = np.zeros((n_sites, n_rows, n_classes, n_classes))
    composed[..., np.arange(n_classes), np.arange(n_classes)] = 1.0
    laws = np.zeros((n_sites, n_rows, n_classes))
    laws[..., 0] = 1.0
    return composed, laws


def split_minor(read_classes: int) -> int:
    """The split-class parameter of ``read_classes`` > 1 classes (classes = 2 minor + 3; science.shared.reads.
    split_class_map): 3, 5, 7, 9 -> 0, 1, 2, 3."""
    return (int(read_classes) - 3) // 2


def design_weights(informative, bin_starts, correlation, window_index, *, bin_stops=None):
    """float64[n, B]: 1 / (1 + (n_w - 1) r) per sample and bin, n_w the informative sites of the bin's reference window
    (grouped by ``window_index`` int64[B]; emissions.SharedEmissions)."""
    starts = np.asarray(bin_starts, dtype=np.int64)
    if len(starts) == 0:
        return np.ones((informative.shape[0], 0), dtype=np.float64)
    counts = _bin_informative_counts(informative, starts, bin_stops)
    return 1.0 / window_design_effect(counts, window_index, correlation)


class _DeferredMatrices:
    """Deferred bin_matrices callback that releases shared D5P rows once its last tempered consumer finishes."""

    def __init__(self, tape, initial, weight, swap_perm, shared, remaining):
        self.tape = tape
        self.initial = initial
        self.weight = weight
        self.swap_perm = swap_perm
        self.shared = shared
        self.remaining = remaining

    def __call__(self):
        result = bin_matrices(
            self.tape, self.initial, self.weight, shared=self.shared, swap_perm=self.swap_perm,
        )
        if self.remaining is not None:
            self.remaining[0] -= 1
            if self.remaining[0] <= 0 and self.shared is not None:
                self.shared.pop("rows", None)
        return result


class _PrebuiltMatrices:
    """Pre-compiled second-strength matrices from a fused coherent Pass 1 sweep; drops buffers on consumption."""

    def __init__(self, matrices, scales):
        self.matrices = matrices
        self.scales = scales
        self.tape = None
        self.shared = None

    def __call__(self):
        result = self.matrices, self.scales
        self.matrices = None
        self.scales = None
        return result


class _DeferredCoherentMatrices:
    """Deferred coherent_bin_matrices callback for a third strength; releases site tables on consumption."""

    def __init__(self, tape, initial, weight):
        self.tape = tape
        self.initial = initial
        self.weight = weight
        self.shared = None

    def __call__(self):
        result = coherent_bin_matrices(self.tape, self.initial, self.weight)
        self.tape = None
        self.initial = None
        self.weight = None
        return result


def _gather_overrides(likelihoods, sites: np.ndarray, samples):
    """Continuous class weights and sparse homozygous donor ratios on the requested axes.

    Sites without an override use the ordinary count law. An unweighted
    override replaces the entire law, suppressing the raw gamma factor.
    """
    from ..shared.observation import _take_override_gl

    n_sites = len(sites)
    empty = (np.empty(0, np.int64), np.empty((0, 0, 2), np.float64))
    weights = np.zeros(n_sites, dtype=np.float64)
    if n_sites == 0:
        return weights, empty
    cur = likelihoods
    while cur is not None and not isinstance(cur, MissedLikelihoods):
        cur = getattr(cur, "source", None)
    if cur is None or cur.override_sites is None or len(cur.override_sites) == 0:
        return weights, empty
    ov = cur.override_sites
    cols = np.asarray(sites, dtype=np.int64)
    if np.any(cols < 0):
        cols = np.where(cols < 0, cols + cur.shape[1], cols)
    pos = np.searchsorted(ov, cols)
    in_bounds = pos < len(ov)
    hit = np.zeros(n_sites, dtype=np.bool_)
    hit[in_bounds] = ov[pos[in_bounds]] == cols[in_bounds]
    if not np.any(hit):
        return weights, empty
    ov_w = getattr(cur, "override_weights", None)
    if ov_w is not None:
        weights[hit] = np.clip(np.asarray(ov_w, dtype=np.float64)[pos[hit]], 0.0, 1.0)
    else:
        weights[hit] = 1.0
    ratios = getattr(cur, "donor_ratios", None)
    if ratios is None:
        return weights, empty
    slots = np.full(n_sites, -1, dtype=np.int64)
    slots[hit] = np.arange(np.count_nonzero(hit), dtype=np.int64)
    batch = np.ascontiguousarray(_take_override_gl(ratios, samples, pos[hit]), dtype=np.float64)
    return weights, (slots, batch)


def _gather_site_inputs(likelihoods, observed, sites, samples, flags, alt_probability, background_frequency):
    gl, seen = gather_sites(likelihoods, observed, sites, samples)
    miss, homozygote_factor = miss_rates(likelihoods, sites)  # the allele-loss channel's rates (gl is already L_m)
    alt_rows = np.vstack([
        np.asarray(alt_probability, dtype=np.float64),
        np.asarray(background_frequency, dtype=np.float64)[None, :],
    ])
    weights, donor = _gather_overrides(likelihoods, sites, samples)
    return gl, seen & flags, miss, homozygote_factor, weights, alt_rows, donor


class ReadEmissionBuilder:
    """An EmissionBuilder (emissions.EmissionBuilder) adding the read state to ``base``'s emissions.

    counts int[N, L_evidence, 2] the contig's REF/ALT counts; positions int64[L_evidence]; survival the all-sample
    survival law; error_rate float64[N]; covering float64[N] covering depth per homologue; cohort float64[L_evidence,
    3]; minor the split-class parameter (2 minor + 3 classes); library int64[N] and survivals (one law per library,
    None for the all-sample law) the libraries; confidence_correlation the confidence strength's correlation (None
    when it equals the path's); label_correlation the label-error strength's (parameters.LABEL_ERROR_CORRELATION;
    None when no decode of this builder reads the label-error statistic).

    The label-independent parts of a sample batch (composed class operators, class laws and class likelihoods:
    functions of the counts, the batch's rows and the component's selected sites only) are cached per (rows, contig
    columns) within ``cache_bytes`` and reused by every later build of the same batch (the copying-model fits, label
    continuity, the decode and the reference painting): the same arrays, so the read matrices are identical whether a
    build hits or computes them. Inserts that do not fit evict the least recently used entries of OTHER site spans (an
    earlier component's); within one span the batches that fit stay (the builds sweep the batches in order, which
    would make plain least-recently-used eviction discard every batch before its reuse). The component memory
    reservation can reduce admission below the contig cache limit. Nothing that depends on the observed
    flags or the tempering weights is cached: the read matrices are built at every call.

    A sample BYPASSES the read state (identity read state: one class, unit matrices, so its chain is the emission
    without read state exactly) when its every called depth over the span is at the deep bound (reads.deep_rows).
    Nothing else bypasses it. A library without measured read sharing (its survival law's status is 'none':
    reads.fit_survival found no lag bin with sharing) is the zero-survival case of the one survival law, not another
    model and not another computation: its samples take the same chain as every other library's, at survival zero,
    with the same foreign class. (At survival zero and without a foreign share, read_factor's bin-level correction
    makes that chain the emission without read state; the tempered per-class factor R_s ** w alone, uncorrected,
    penalised heterozygous label pairs: sum_s pi_s R_s ** w < 1, about 8 nats per bin measured, lab421
    421b_lr_tempering_form.)

    ``corrected_rows``: the samples whose likelihood rows QC A replaced (stages.painting.contamination.
    corrected_evidence_with_rows). They carry no uniform foreign class (foreign_depth): their likelihoods already hold
    a fitted foreign-read model, so the class's GL-anchored donor ratios would explain the same reads a second time.
    Their foreign class forms no donor ratio either (foreign_counts), as an uncovered row's: with no entry and no
    arrival it carries no mass, but its ratios on contaminated reads would still dominate the unreachable classes'
    backward messages and underflow the own classes (long reads, sim_final2 chr13).

    The foreign class has one entry whatever the number of founders. A fixed-recipient-pair sweep over
    founder and BACKGROUND donors supplies the conditional foreign factor. Only occupancy persists across
    recipient switches (read_operator.coherent_bin_matrices)."""

    def __init__(self, base, counts, positions, survival: reads.ReadSurvival, error_rate, covering, cohort, minor,
                 parameters: ReadStateParameters, confidence_correlation=None, library=None, survivals=None, *,
                 cache_bytes: int = READ_STATE_CACHE_BYTES, map_work=None, unit_batches: bool = False,
                 label_correlation=None, foreign_read_share: float | np.ndarray = 0.0,
                 corrected_rows=(), contamination_weights=None, allele_misread=0.0,
                 heterozygote=None, het_inverse: float = 0.0):
        self.base = base

        self.counts = counts
        self.positions = np.asarray(positions, dtype=np.int64)
        self.survival = survival
        n = counts.shape[0]
        self.foreign_read_share = foreign_read_share
        self.library = np.zeros(n, dtype=np.int64) if library is None else np.asarray(library, dtype=np.int64)
        self.survivals = [survival] if survivals is None else [survival if v is None else v for v in survivals]
        self.error_rate = np.asarray(error_rate, dtype=np.float64)
        self.heterozygote = (
            np.full(n, 0.5, dtype=np.float64)
            if heterozygote is None
            else np.broadcast_to(np.asarray(heterozygote, dtype=np.float64), (n,)).copy()
        )
        self.het_inverse = float(het_inverse)
        self.covering = np.asarray(covering, dtype=np.float64)
        if contamination_weights is not None:
            cw = np.clip(np.asarray(contamination_weights, dtype=np.float64), 0.0, 1.0)
            self.contamination_weights = np.broadcast_to(cw, (n,)).copy()
        else:
            self.contamination_weights = np.zeros(n, dtype=np.float64)
            if len(corrected_rows):
                self.contamination_weights[np.asarray(corrected_rows, dtype=np.int64)] = 1.0
        self.corrected = self.contamination_weights >= 1.0
        self.cohort = cohort
        self.allele_misread = allele_misread
        self.minor = int(minor)
        self.parameters = parameters
        self._offset_widths = []
        for index, law in enumerate(self.survivals):
            if law.loss > 0.0:
                # Smoothly ramp pilot width from parameters.offsets to full offset_pilot_width across loss in (0, 0.01]
                # so tiny positive loss near zero avoids a 3 -> 7..33 workspace jump while keeping full support at >= 1% (D08-06).
                full_width = reads.offset_pilot_width(self.covering[self.library == index], law.loss, parameters)
                s_ramp = min(max(float(law.loss) / 0.01, 0.0), 1.0)
                w_ramp = s_ramp * s_ramp * (3.0 - 2.0 * s_ramp)
                eff_width = int(round(parameters.offsets + w_ramp * (full_width - parameters.offsets)))
                self._offset_widths.append(max(parameters.offsets, eff_width))
            else:
                self._offset_widths.append(parameters.offsets)
        self._max_offsets = max(self._offset_widths, default=parameters.offsets)
        self.confidence_correlation = confidence_correlation
        self.label_correlation = label_correlation
        self.cache_bytes = int(cache_bytes)
        self._parts = OrderedDict()             # (rows_digest, sites_digest) -> (composed, laws, class_lik, cond_loss)
        self._parts_bytes = 0
        self._part_seq = 0
        self._site_entries: dict[str, OrderedDict[tuple[str, str], int]] = {}
        self._site_heap: list[tuple[int, str]] = []
        self.table_cache_bytes = READ_TABLE_CACHE_BYTES
        self._last_build_at = None              # bounded single-entry cache for repeated build_at bin slices
        self._deep: OrderedDict[tuple[str, int, int], np.ndarray] = OrderedDict()  # (rows_digest, first, last) -> bool[n]
        self._deep_bytes = 0
        self._statistics = dict(hits=0, misses=0, stored=0, evicted=0, uncached=0)
        # Independent table builds use the caller's ordered work map. Site kernels use its ambient Numba team.
        self.map_work = map_work
        # ``unit_batches``: a batch whose every sample bypasses the read state is returned with ONE class (C = 1: unit
        # read matrices, log scale 0, class law 1) instead of C classes of which only the first is ever reached: the
        # same chain and the same values (the other classes carry exact zeros), at the cost of the chain without read
        # state. The consumers read C from the arrays (2 minor + 3 = 1: minor = UNIT_MINOR)
        self.unit_batches = bool(unit_batches)
        self._tables = OrderedDict()            # reads.build_tables' cache, kept across the contig's batches
        self._depth_cache: reads.DepthCache | None = None
        # Optional fine-to-reference cache of depth pilot widths on complete evidence spans.
        self.offset_support: dict[tuple[int, int], np.ndarray] = {}
        self.offset_cache_bytes = 0

    def enable_depth_cache(self) -> None:
        """Use bounded, support-aware depth tables for this builder's sequential painting batches."""
        if self._depth_cache is None:
            self._tables.clear()
            self._depth_cache = reads.DepthCache(self.covering, self.parameters)

    @property
    def adaptive_offsets(self) -> bool:
        """Whether any library uses a depth pilot wider than the base offset support."""
        return self._max_offsets > self.parameters.offsets

    @property
    def foreign_read_share(self) -> bool:
        """Whether the builder has a nonzero declared share."""
        return self._foreign_active

    @foreign_read_share.setter
    def foreign_read_share(self, share):
        values = np.asarray(share, dtype=np.float64)
        self.sample_read_share = np.broadcast_to(values, (self.counts.shape[0],))
        self._foreign_active = bool(np.any(self.sample_read_share))
        self._last_build_at = None

    def cache_statistics(self) -> dict:
        """Counters of the parts cache (diagnostic): hits, misses, stored, evicted, uncached inserts, bytes held."""
        return dict(
            self._statistics,
            bytes=self._parts_bytes,
            entries=len(self._parts),
            table_bytes=(reads._held_bytes(self._tables) if self._depth_cache is None else self._depth_cache.nbytes),
        )

    def sample_bytes(self, sites, n_labels: int, n_bins: int, confidence: bool | int, *, search: bool = True) -> int:
        """Working bytes per sample of one build over the selected contig columns ``sites`` with ``n_labels`` labels
        (BACKGROUND included) and ``n_bins`` bins: the read matrices and log scales at the path strength (and at
        ``confidence`` further strengths: the confidence and the label-error strength when each differs; a bool counts
        one), the label-independent parts at the selected sites, the genotype
        likelihoods, and the transient inputs of the parts over the evidence span (counts, offset weights and
        messages and posteriors, per-gap class operators). Path search carries two directional histories, and a fit
        carries one forward history per active sample (``search=False``)."""
        sites = np.asarray(sites)
        if not len(sites):
            return 1
        classes, offsets = 2 * self.minor + 3, self._max_offsets
        width = classes + 1 if self.foreign_read_share else classes
        pairs = n_labels * (n_labels + 1) // 2
        part_bytes = len(sites) * ((classes * classes + 5 * classes) * 8 + 4 * 8 + 1)
        if width > classes:
            # the chain with the foreign class (operators, laws), its survival and donor-ratio counts
            part_bytes += len(sites) * (width * width + width + 3) * 8
        span = int(sites[-1]) - int(sites[0]) + 1
        # Peak depth-chain workspace includes both directional messages and its site marginal.
        transient = (span * (4 + 5 * offsets + classes * classes) + offsets * offsets) * 8
        tracks = 2 * n_labels - 1
        history_rows = 2 if search else 1
        # Strengths share the raw tape (or coherent site tables); tempering happens per bin with zero full copy.
        # Any finite positive carry can require a gamma table.
        n_total = self.counts.shape[0]
        has_gamma = n_total > 0 and bool(
            np.any((self.contamination_weights < 1.0) & (self._sample_carry_bp(np.arange(n_total, dtype=np.int64)) > 0.0))
        )
        gamma_bytes = 8 * len(sites) if has_gamma else 0
        tape_bytes = len(sites) * max(ALLELE_FACTOR_ROWS * width, 4 * classes + 9) * 8 + gamma_bytes
        matrices = (1 + int(confidence)) * pairs * n_bins * (4 * width * width + 16)
        if self.foreign_read_share:
            # One donor slot per selected site and at most two ratios per cell.
            tape_bytes += 24 * len(sites)
            # _plan_coherent_runs / _fill_coherent_runs: at most ceil(L_b / 2) unobserved runs per bin, each
            # allocating run_chain, run_for, run_fa, run_fv, run_ff, plus bin_k0/k1 and sched_site/run.
            max_runs = min(len(sites), (len(sites) + n_bins) // 2)
            run_bytes = (width * width + 3 + 2 * classes * classes + classes) * 8
            correction = max_runs * run_bytes + 16 * (len(sites) + n_bins)
        else:
            # _correction_rows: rows + cols (each 8 * U * B * W), logs + col_logs (each 8 * U * B),
            # plus law_entry and law_exit (each 8 * B * W).
            correction = 16 * pairs * n_bins * (width + 1) + 16 * n_bins * width
        history = history_rows * working_set_bytes(tracks, n_bins, width, search=search)
        return int(part_bytes + max(transient, matrices + max(tape_bytes + correction, history)))

    def matrix_bytes(self, n_labels: int, n_bins: int, n_sites: int | None = None) -> int:
        """Bytes of a batch's read matrices and log scales per sample."""
        classes = 2 * self.minor + 3 + (1 if self.foreign_read_share else 0)
        pairs = n_labels * (n_labels + 1) // 2
        return int(pairs * n_bins * (classes * classes * 4 + 16))

    def fit_bytes(self, sites, n_labels: int, n_bins: int) -> int:
        """Per-sample fit input: the bin action and the ordered scalar emissions."""
        return self.matrix_bytes(n_labels, n_bins, len(sites)) + 8 * n_labels * n_labels * n_bins

    def batch_samples(self, sites, n_labels: int, n_bins: int, confidence: bool | int, requested: int,
                      budget: int = READ_STATE_BATCH_BYTES) -> int:
        """The sample batch for ``requested`` CPUs whose read-state working set (sample_bytes) fits ``budget``: the
        requested batch where it fits, else as many samples as fit (at least one)."""
        return max(1, min(int(requested), int(budget) // self.sample_bytes(sites, n_labels, n_bins, confidence)))

    def _swap_perm(self, width: int) -> np.ndarray:
        """int64[width]: homologue-swap class permutation (own classes swapped, foreign class fixed)."""
        return full_swap_classes(self.minor, width)

    def _sample_carry_bp(self, rows: np.ndarray) -> np.ndarray:
        """float64[n]: fitted read-survival carry length (bp) per sample (0.0 when absent or non-finite)."""
        carries = np.array(
            [
                0.0 if law.carry_bp is None or not math.isfinite(law.carry_bp) else float(law.carry_bp)
                for law in self.survivals
            ],
            dtype=np.float64,
        )
        return carries[self.library[rows]]

    def gamma_weights(self, rows: np.ndarray, bypass: np.ndarray | None = None) -> np.ndarray:
        """Anchor the count law by estimated sharing, attenuated continuously by contamination weight (D08-02, D08-07).

        Decoupled from the deep-read own-class bypass because Beta-Binomial overdispersion and allele balance do
        not vanish at ``depth == deep_bound``.
        """
        weight = sharing_weight(self._sample_carry_bp(rows))
        weight *= 1.0 - self.contamination_weights[rows]
        return weight

    def _operator_bypass(self, rows: np.ndarray, deep: np.ndarray) -> np.ndarray:
        """bool[n]: samples whose entire read operator is exact identity (deep own-class split AND no active
        foreign class AND no active BB/balance gamma anchoring; D08-07)."""
        if not np.any(deep):
            return deep
        has_foreign = self.foreign_depth(rows) > 0.0
        gw = self.gamma_weights(rows, deep)
        has_gamma = (gw > 0.0) & ((self.heterozygote[rows] != 0.5) | (self.het_inverse > 0.0))
        return deep & (~has_foreign) & (~has_gamma)

    def _build_coherent_tape(self, rows, sites, gl, observed, alt_rows, epsilon, starts, stops,
                             miss=None, homozygote_factor=0.0, is_override=None, donor=None):
        deep, trans_own, law_own, class_lik, cond_loss = self._site_parts_with_loss(rows, sites)
        depth = self.foreign_depth(rows)
        counts = self.foreign_counts(rows, sites)
        survival, _ = self._foreign_survival(rows, sites)
        background = background_likelihoods(gl, gather_laws(self.cohort, sites, rows))
        gamma_weight = self.gamma_weights(rows, deep)
        op_bypass = self._operator_bypass(rows, deep)
        tape, initial = coherent_site_tables(
            (trans_own, law_own, class_lik), observed, alt_rows, gl, background, epsilon, starts, stops,
            counts, self.error_rate[rows], cond_loss, survival, depth, op_bypass,
            self.allele_misread, miss=miss, homozygote_factor=homozygote_factor,
            het_q=self.heterozygote[rows], het_inv=self.het_inverse,
            apply_gamma=gamma_weight > 0.0, is_override=is_override, gamma_weight=gamma_weight,
            background_prior=FOREIGN_BACKGROUND_PRIOR, donor=donor,
        )
        return tape, initial, op_bypass

    def __call__(self, likelihoods, observed, sites, samples, alt_probability, background_frequency, bin_starts,
                 bin_stops, config, *, robustness_epsilon, site_correlation, parts=None, columns=None,
                 window_index=None, path_only=False):
        # ``columns``: a resident copy's contig columns (emissions.contig_columns): ``sites`` then index the copy (the
        # GL gather), and the contig-wide counts, positions and cohort are read at contig_columns(sites, columns)
        w_idx = (
            np.arange(len(bin_starts), dtype=np.int64)
            if window_index is None
            else np.asarray(window_index, dtype=np.int64)
        )
        if parts is not None or len(sites) == 0:
            return self.base(
                likelihoods, observed, sites, samples, alt_probability, background_frequency, bin_starts, bin_stops,
                config, robustness_epsilon=robustness_epsilon, site_correlation=site_correlation, parts=parts,
                window_index=w_idx,
                **({} if columns is None else {"columns": columns}),
            )
        raw_untemp, flags, informative = self.base(
            likelihoods, observed, sites, samples, alt_probability, background_frequency, bin_starts, bin_stops,
            config, robustness_epsilon=robustness_epsilon, site_correlation=0.0, parts=None,
            window_index=w_idx,
            **({} if columns is None else {"columns": columns}),
        )
        sites = np.asarray(sites, dtype=np.int64)
        contig = contig_columns(sites, columns)
        start, stop, step = samples.indices(self.counts.shape[0])
        rows = np.arange(start, stop, step, dtype=np.int64)
        carry_bp = self._sample_carry_bp(rows)
        pos = self.positions[contig]
        n_rows = len(rows)
        n_bins = len(bin_starts)
        # P8-04: compute WindowDesign (including _window_read_de_symmetric) once per batch across all strengths.
        need_conf = (
            not path_only
            and self.confidence_correlation is not None
            and float(self.confidence_correlation) != float(site_correlation)
        )
        need_label = (
            not path_only
            and self.label_correlation is not None
            and float(self.label_correlation) != float(site_correlation)
            and (self.confidence_correlation is None or float(self.label_correlation) != float(self.confidence_correlation))
        )
        need_design = n_rows > 0 and n_bins > 0 and (
            float(site_correlation) != 0.0
            or (need_conf and float(self.confidence_correlation) != 0.0)
            or (need_label and float(self.label_correlation) != 0.0)
        )
        design = window_design(pos, informative, bin_starts, bin_stops, w_idx, carry_bp) if need_design else None
        de_cur = (
            np.ones((n_rows, n_bins), dtype=np.float64)
            if (design is None or float(site_correlation) == 0.0)
            else design.divisor(float(site_correlation))
        )
        raw_arr = np.asarray(raw_untemp)
        raw = raw_arr / de_cur[:, None, :] if raw_arr.size else raw_untemp

        # Label-continuity decisions only decode the path strength. Avoid the additional
        # matrix sweep for a confidence or label-error posterior that will never be read.
        conf_weight = conf_ratio = None
        if need_conf:
            de_conf = (
                np.ones((n_rows, n_bins), dtype=np.float64)
                if (design is None or float(self.confidence_correlation) == 0.0)
                else design.divisor(float(self.confidence_correlation))
            )
            conf_weight = np.ascontiguousarray(1.0 / de_conf, dtype=np.float64)
            conf_ratio = np.ascontiguousarray(de_cur / de_conf, dtype=np.float64)
        label_weight = label_ratio = None
        if need_label:
            de_label = (
                np.ones((n_rows, n_bins), dtype=np.float64)
                if (design is None or float(self.label_correlation) == 0.0)
                else design.divisor(float(self.label_correlation))
            )
            label_weight = np.ascontiguousarray(1.0 / de_label, dtype=np.float64)
            label_ratio = np.ascontiguousarray(de_cur / de_label, dtype=np.float64)

        if self._unit_batch(rows, contig):
            unit = _unit_read_emissions(
                raw, len(alt_probability), len(rows), len(bin_starts),
                confidence_ratio=conf_ratio, label_ratio=label_ratio,
            )
            return unit, flags, informative
        weight = np.ascontiguousarray(1.0 / de_cur, dtype=np.float64)
        gl, seen, miss, homozygote_factor, is_override, alt_rows, donor = _gather_site_inputs(
            likelihoods, observed, sites, samples, flags, alt_probability, background_frequency,
        )

        if self.foreign_read_share:
            ctape, initial, bypass = self._build_coherent_tape(
                rows, contig, gl, seen, alt_rows, robustness_epsilon, bin_starts, bin_stops,
                miss=miss, homozygote_factor=homozygote_factor, is_override=is_override, donor=donor,
            )
            confidence = None
            label = None
            if conf_weight is not None:
                (matrices, log_scale), (conf_mat, conf_log) = coherent_bin_matrices(
                    ctape, initial, weight, weight2=conf_weight,
                )
                confidence = _PrebuiltMatrices(conf_mat, conf_log)
                if label_weight is not None:
                    label = _DeferredCoherentMatrices(ctape, initial, label_weight)
            elif label_weight is not None:
                (matrices, log_scale), (lbl_mat, lbl_log) = coherent_bin_matrices(
                    ctape, initial, weight, weight2=label_weight,
                )
                label = _PrebuiltMatrices(lbl_mat, lbl_log)
            else:
                matrices, log_scale = coherent_bin_matrices(ctape, initial, weight)
            emissions = ReadEmissions(
                raw, matrices, log_scale, initial, self.minor, confidence, label, bypass=bypass,
                confidence_ratio=conf_ratio, label_ratio=label_ratio,
            )
            return emissions, flags, informative

        tape, initial = self._build_own_tape(
            rows, contig, gl, seen, alt_rows, robustness_epsilon, bin_starts, bin_stops,
            miss, homozygote_factor, is_override,
        )
        perm = self._swap_perm(initial.shape[1])
        # Share unordered pair representatives whenever > 1 build shares a tape; retain shared D5P rows only
        # while a deferred non-unit build still needs them, and drop them once those builds finish.
        need_conf_rows = conf_weight is not None and bool(np.any(conf_weight != 1.0))
        need_label_rows = label_weight is not None and bool(np.any(label_weight != 1.0))
        remaining = [int(need_conf_rows) + int(need_label_rows)]
        shared = {} if (conf_weight is not None or label_weight is not None) else None
        matrices, log_scale = bin_matrices(
            tape, initial, weight, shared=shared, swap_perm=perm,
        )
        if shared is not None and remaining[0] == 0:
            # Share representatives without retaining untempered D5P rows.
            shared.pop("rows", None)
        confidence = None
        if conf_weight is not None:
            # deferred: built when the decode asks (ReadEmissions.at_confidence), from this batch's same inputs
            confidence = _DeferredMatrices(
                tape, initial, conf_weight, perm,
                shared, remaining if need_conf_rows else None,
            )
        label = None
        if label_weight is not None:
            # deferred as the confidence matrices: built when an opt-in label-error diagnostic decode asks (at_label)
            label = _DeferredMatrices(
                tape, initial, label_weight, perm,
                shared, remaining if need_label_rows else None,
            )
        emissions = ReadEmissions(
            raw, matrices, log_scale, initial, self.minor, confidence, label, bypass=tape[8],
            confidence_ratio=conf_ratio, label_ratio=label_ratio,
        )
        return emissions, flags, informative

    @staticmethod
    def _match_array_keys(arrays: tuple, prev_entries: list | None) -> tuple[bool, list[tuple[np.ndarray | None, str | None]]]:
        """Match key arrays in O(1) via identity for owned read-only arrays, else by content digest."""
        matched = prev_entries is not None and len(prev_entries) == len(arrays)
        entries: list[tuple[np.ndarray | None, str | None]] = []
        for idx, raw_arr in enumerate(arrays):
            arr = raw_arr if isinstance(raw_arr, np.ndarray) else np.asarray(raw_arr)
            owned_ro = isinstance(arr, np.ndarray) and (not arr.flags.writeable) and (arr.base is None)
            prev = prev_entries[idx] if matched else None
            if prev is not None and owned_ro and prev[0] is arr:
                entries.append(prev)
                continue
            if prev is not None:
                sig = array_digest(arr)
                prev_sig = prev[1]
                if prev_sig is None and prev[0] is not None:
                    prev_sig = array_digest(prev[0])
                    prev_entries[idx] = (prev[0], prev_sig)
                if sig == prev_sig:
                    entries.append((arr if owned_ro else None, sig))
                    continue
                matched = False
                entries.append((arr, None) if owned_ro else (None, sig))
            else:
                entries.append((arr, None) if owned_ro else (None, array_digest(arr)))
        return matched, entries

    def build_at(self, likelihoods, observed, sites, samples, alt_probability, background_frequency, bin_starts,
                 bin_stops, config, *, robustness_epsilon, site_correlation, bins, columns=None, window_index=None):
        """The batch of a build (__call__) at the bins ``bins`` only (int64 indices into ``bin_starts``, ascending,
        unique): (ReadEmissions whose raw, read and read_log hold those bins in that order (axis 2: position k is bin
        bins[k]), flags, informative of every bin).

        With ``foreign_read_share=True``, the coherent chain is forward-only and is computed through the requested
        prefix (doubling the prefix when consecutive cached queries advance so sequential per-bin calls amortize to
        O(N K^2 L)). With ``foreign_read_share=False``, mirror-symmetric carry correction uses all bins so results
        match ``__call__`` bit for bit. When ``cache_bytes > 0`` and the cached build fits, repeated queries on the
        same inputs slice a single cached entry in O(N K^2 |bins|) instead of rebuilding all ``L`` sites; like
        ``SharedEmissions``, ``likelihoods``, ``observed`` and ``self.counts`` are assumed immutable between calls.
        For full-contig multi-bin consumers prefer ``__call__``. No deferred confidence matrices.
        """
        bins = np.asarray(bins, dtype=np.int64)
        bin_starts = np.asarray(bin_starts, dtype=np.int64)
        bin_stops = np.asarray(bin_stops, dtype=np.int64)
        # Resolve negative indices against the full grid before checking ascending/unique (A22-B7).
        n_bins = len(bin_starts)
        bins = np.where(bins < 0, bins + n_bins, bins)
        if len(bins) > 0 and (np.any(bins < 0) or np.any(bins >= n_bins)):
            raise IndexError(f"build_at bin index out of bounds for {n_bins} bins")
        if len(bins) > 1 and np.any(np.diff(bins) <= 0):
            raise ValueError("build_at needs ascending, unique bins")
        w_idx = (
            np.arange(n_bins, dtype=np.int64)
            if window_index is None
            else np.asarray(window_index, dtype=np.int64)
        )
        sites = np.asarray(sites, dtype=np.int64)
        contig = contig_columns(sites, columns)
        start, stop, step = samples.indices(self.counts.shape[0])
        rows = np.arange(start, stop, step, dtype=np.int64)
        if len(sites) == 0 or n_bins == 0:
            raw_untemp, flags, informative = self.base(
                likelihoods, observed, sites, samples, alt_probability, background_frequency, bin_starts, bin_stops,
                config, robustness_epsilon=robustness_epsilon, site_correlation=0.0,
                window_index=w_idx,
                **({} if columns is None else {"columns": columns}),
            )
            raw_arr = np.asarray(raw_untemp)
            raw = np.ascontiguousarray(raw_arr[:, :, bins]) if raw_arr.size else raw_untemp
            return _unit_read_emissions(raw, len(alt_probability), len(rows), len(bins)), flags, informative

        can_cache = self.cache_bytes > 0
        need_prefix = int(bins.max(initial=0)) + 1 if self.foreign_read_share else n_bins
        meta_key = (
            start,
            stop,
            step,
            float(robustness_epsilon) + 0.0,
            float(site_correlation) + 0.0,
            float(config.emission_log_floor) + 0.0,
            bool(self.foreign_read_share),
            float(self.het_inverse) + 0.0,
            bool(self.unit_batches),
        )
        if not can_cache:
            self._last_build_at = None
        cached = self._last_build_at if can_cache else None
        same_key = False
        arr_entries: list[tuple[np.ndarray | None, str | None]] | None = None
        if can_cache:
            prev_entries = (
                cached["entries"]
                if (
                    cached is not None
                    and cached["meta"] == meta_key
                    and cached["likelihoods"] is likelihoods
                    and cached["observed"] is observed
                )
                else None
            )
            same_key, arr_entries = self._match_array_keys(
                (
                    sites, contig, alt_probability, background_frequency,
                    bin_starts, bin_stops, w_idx, self.sample_read_share, self.heterozygote,
                ),
                prev_entries,
            )
            prev_entries = None
        if same_key and cached is not None and cached["prefix"] >= need_prefix:
            full_raw = cached["raw"]
            raw = np.ascontiguousarray(full_raw[:, :, bins]) if full_raw.size else full_raw
            if cached["is_unit"]:
                return (
                    _unit_read_emissions(raw, cached["n_named"], len(rows), len(bins)),
                    cached["flags"],
                    cached["informative"],
                )
            return (
                ReadEmissions(
                    raw,
                    np.ascontiguousarray(cached["matrices"][:, :, bins]),
                    np.ascontiguousarray(cached["log_scale"][:, :, bins]),
                    cached["initial"].copy(),
                    self.minor,
                    bypass=cached["bypass"].copy(),
                ),
                cached["flags"],
                cached["informative"],
            )

        if same_key and cached is not None:
            full_raw = cached["raw"]
            flags = cached["flags"]
            informative = cached["informative"]
            full_weight = cached["full_weight"]
            prev_prefix = int(cached["prefix"])
            initial_bytes = int(cached["initial"].nbytes)
            bypass_bytes = int(cached["bypass"].nbytes)
            width = int(cached["initial"].shape[1])
            cached = None
            self._last_build_at = None
            ro_bytes = (
                sum(int(ref.nbytes) for ref, _ in arr_entries if ref is not None)
                if arr_entries is not None
                else 0
            )
            fixed_bytes = int(
                full_raw.nbytes + full_weight.nbytes + initial_bytes + bypass_bytes
                + flags.nbytes + informative.nbytes + ro_bytes
            )
            n_pairs = (len(alt_probability) + 1) * (len(alt_probability) + 2) // 2
            per_bin = len(rows) * n_pairs * (4 * width * width + 8)
            budget_left = max(0, self.cache_bytes - self._parts_bytes - fixed_bytes)
            max_fit = (
                (n_bins if self.cache_bytes - self._parts_bytes >= fixed_bytes else 0)
                if per_bin == 0
                else budget_left // per_bin
            )
            use_prefix = min(n_bins, max(need_prefix, min(2 * prev_prefix, max_fit)))
        else:
            cached = None
            self._last_build_at = None
            raw_untemp, flags, informative = self.base(
                likelihoods, observed, sites, samples, alt_probability, background_frequency, bin_starts, bin_stops,
                config, robustness_epsilon=robustness_epsilon, site_correlation=0.0,
                window_index=w_idx,
                **({} if columns is None else {"columns": columns}),
            )
            carry_bp = self._sample_carry_bp(rows)
            de_cur = read_design_effect(
                self.positions[contig], informative, bin_starts, bin_stops, w_idx, site_correlation, carry_bp,
            )
            raw_arr = np.asarray(raw_untemp)
            if self._unit_batch(rows, contig):
                full_raw = raw_arr / de_cur[:, None, :] if raw_arr.size else raw_arr
                raw = np.ascontiguousarray(full_raw[:, :, bins]) if full_raw.size else raw_untemp
                if can_cache and arr_entries is not None:
                    ro_bytes = sum(int(ref.nbytes) for ref, _ in arr_entries if ref is not None)
                    entry_bytes = int(full_raw.nbytes + flags.nbytes + informative.nbytes + ro_bytes)
                    if entry_bytes <= max(0, self.cache_bytes - self._parts_bytes):
                        self._last_build_at = dict(
                            meta=meta_key, entries=arr_entries, likelihoods=likelihoods, observed=observed,
                            raw=full_raw, flags=flags, informative=informative, is_unit=True,
                            n_named=len(alt_probability), prefix=n_bins,
                        )
                return _unit_read_emissions(raw, len(alt_probability), len(rows), len(bins)), flags, informative
            full_raw = raw_arr / de_cur[:, None, :] if raw_arr.size else raw_arr
            full_weight = np.ascontiguousarray(1.0 / de_cur, dtype=np.float64)
            use_prefix = need_prefix

        gl, seen, miss, homozygote_factor, is_override, alt_rows, donor = _gather_site_inputs(
            likelihoods, observed, sites, samples, flags, alt_probability, background_frequency,
        )
        if self.foreign_read_share:
            use_starts = bin_starts[:use_prefix]
            use_stops = bin_stops[:use_prefix]
            weight = np.ascontiguousarray(full_weight[:, :use_prefix])
        else:
            # Mirror-symmetric carry_correction uses all bins so build_at matches __call__ identically.
            use_starts = bin_starts
            use_stops = bin_stops
            weight = full_weight
        deep_rows = (
            self._bypassed(rows, int(contig[0]), int(contig[-1]) + 1)
            if len(rows) > 0
            else np.zeros(0, dtype=np.bool_)
        )
        bypass = self._operator_bypass(rows, deep_rows) if len(rows) > 0 else deep_rows
        if can_cache and arr_entries is not None:
            full_matrices, full_log_scale, initial = self.own_blocks(
                rows, contig, gl, seen, alt_rows, robustness_epsilon, use_starts, use_stops,
                weight, bins=None, miss=miss, homozygote_factor=homozygote_factor, is_override=is_override, donor=donor,
            )
            ro_bytes = sum(int(ref.nbytes) for ref, _ in arr_entries if ref is not None)
            entry_bytes = int(
                full_raw.nbytes + full_weight.nbytes + full_matrices.nbytes + full_log_scale.nbytes
                + initial.nbytes + bypass.nbytes + flags.nbytes + informative.nbytes + ro_bytes
            )
            if entry_bytes <= max(0, self.cache_bytes - self._parts_bytes):
                self._last_build_at = dict(
                    meta=meta_key, entries=arr_entries, likelihoods=likelihoods, observed=observed,
                    raw=full_raw, full_weight=full_weight, matrices=full_matrices, log_scale=full_log_scale,
                    initial=initial, bypass=bypass, flags=flags, informative=informative, is_unit=False,
                    n_named=len(alt_probability), prefix=use_prefix,
                )
            raw = np.ascontiguousarray(full_raw[:, :, bins]) if full_raw.size else full_raw
            matrices = np.ascontiguousarray(full_matrices[:, :, bins])
            log_scale = np.ascontiguousarray(full_log_scale[:, :, bins])
            return ReadEmissions(raw, matrices, log_scale, initial.copy(), self.minor, bypass=bypass.copy()), flags, informative

        matrices, log_scale, initial = self.own_blocks(
            rows, contig, gl, seen, alt_rows, robustness_epsilon, use_starts, use_stops,
            weight, bins=bins, miss=miss, homozygote_factor=homozygote_factor, is_override=is_override, donor=donor,
        )
        raw = np.ascontiguousarray(full_raw[:, :, bins]) if full_raw.size else full_raw
        return ReadEmissions(raw, matrices, log_scale, initial, self.minor, bypass=bypass), flags, informative

    def own_blocks(self, rows, sites, gl, observed, alt_rows, epsilon, starts, stops, weight, *, bins=None,
                   miss=None, homozygote_factor=0.0, is_override=None, donor=None):
        """(read matrices, log scales, entry class law) of the batch's whole read chain (the foreign class included
        when carried) for a consumer with gathered site inputs (``gl`` through the allele-loss channel at ``miss``)."""
        if self.foreign_read_share:
            ctape, initial, _ = self._build_coherent_tape(
                rows, sites, gl, observed, alt_rows, epsilon, starts, stops,
                miss=miss, homozygote_factor=homozygote_factor, is_override=is_override, donor=donor,
            )
            matrices, log_scale = coherent_bin_matrices(ctape, initial, weight, bins=bins)
            return matrices, log_scale, initial
        tape, initial = self._build_own_tape(
            rows, sites, gl, observed, alt_rows, epsilon, starts, stops, miss, homozygote_factor, is_override,
        )
        matrices, log_scale = bin_matrices(
            tape, initial, weight, bins, swap_perm=self._swap_perm(initial.shape[1]),
        )
        return matrices, log_scale, initial

    def _site_parts_with_loss(self, rows: np.ndarray, contig: np.ndarray):
        """(deep bool[n], composed [L, n, C, C], laws [L, n, C], class_lik [n, L, 4, C], cond_loss [n, L])."""
        n_classes = 1 if self._unit_batch(rows, contig) else 2 * self.minor + 3
        if n_classes > 1 and len(contig) and len(rows) and len(np.unique(self.library[rows])) == 1:
            library = int(self.library[rows[0]])
            if not self._bypassed(rows, int(contig[0]), int(contig[-1]) + 1).any():
                composed, laws, class_lik, cond_loss = self._label_independent(rows, contig, self.survivals[library])
                return np.zeros(len(rows), dtype=bool), composed, laws, class_lik, cond_loss
        deep = np.zeros(len(rows), dtype=bool)
        composed, laws = _blank_chain(len(contig), len(rows), n_classes)
        class_lik = np.ones((len(rows), len(contig), 4, n_classes))
        cond_loss = np.zeros((len(rows), len(contig)), dtype=np.float64)
        if not len(contig) or not len(rows):
            return deep, composed, laws, class_lik, cond_loss
        first, last = int(contig[0]), int(contig[-1]) + 1
        for library in np.unique(self.library[rows]):
            local = np.flatnonzero(self.library[rows] == library)           # positions within the batch
            bypassed = self._bypassed(rows[local], first, last)
            deep[local[bypassed]] = True
            if np.any(bypassed):
                # Continuous conditional loss at deep sites matches the stationary library loss (D08-07).
                cond_loss[local[bypassed]] = float(self.survivals[library].loss)
            shallow = local[~bypassed]
            if len(shallow):
                comp_s, law_s, clik_s, closs_s = self._label_independent(
                    rows[shallow], contig, self.survivals[library],
                )
                composed[:, shallow] = comp_s
                laws[:, shallow] = law_s
                class_lik[shallow] = clik_s
                cond_loss[shallow] = closs_s
        return deep, composed, laws, class_lik, cond_loss

    def site_parts(self, sites, samples, columns=None):
        """(deep bool[n], composed operators float64[L, n, C, C], class laws float64[L, n, C], class likelihoods
        float64[n, L, 4, C]) of the sample batch ``samples`` at the selected contig columns ``sites``
        (contig_columns with ``columns``): the per-site parts of the read state for a consumer that needs its sites, not
        only the bins' products (the pedigree's within-bin class posteriors, science.pedigree.read_sources). A sample
        bypassing the read state (deep at every site; flagged in the first
        array) keeps identity operators, class 0's law and unit likelihoods: C = 1 for its consumers. The
        label-independent parts are the cached ones of this batch's builds."""
        sites = np.asarray(sites, dtype=np.int64)
        contig = contig_columns(sites, columns)
        if isinstance(samples, slice):
            start, stop, step = samples.indices(self.counts.shape[0])
            rows = np.arange(start, stop, step, dtype=np.int64)
        else:
            rows = np.asarray(samples, dtype=np.int64)
        deep, composed, laws, class_lik, _ = self._site_parts_with_loss(rows, contig)
        return deep, composed, laws, class_lik

    def site_operators(self, sites, samples, columns=None, laws=False):
        """(deep bool[n], composed operators float64[L, n, C, C]) of the sample batch ``samples`` at the selected
        contig columns ``sites``: site_parts' first two parts without the class likelihoods, for a consumer
        that reads only the chain's memory (science.assembly.evidence: the read-sharing correction). With ``laws``
        a third part, the class laws float64[L, n, C] (site_parts' third part). C is always 2 minor + 3; a sample
        bypassing the read state (flagged in the first array) keeps identity operators and class 0's law.
        Nothing is cached: the values are the ones site_parts returns."""
        sites = np.asarray(sites, dtype=np.int64)
        contig = contig_columns(sites, columns)
        start, stop, step = samples.indices(self.counts.shape[0])
        rows = np.arange(start, stop, step, dtype=np.int64)
        n_classes = 2 * self.minor + 3
        deep = np.zeros(len(rows), dtype=bool)

        def chain(batch, survival):
            parts = self._depth_chain(batch, contig, survival)
            return parts[0], (reads.site_laws_fast(parts[1], parts[3], parts[4], parts[5]) if laws else None)

        def result(composed, class_laws):
            return (deep, composed, class_laws) if laws else (deep, composed)

        if not len(sites) or not len(rows):
            return result(*_blank_chain(len(sites), len(rows), n_classes))
        first, last = int(contig[0]), int(contig[-1]) + 1
        libraries = np.unique(self.library[rows])
        if len(libraries) == 1 and not self._bypassed(rows, first, last).any():
            return result(*chain(rows, self.survivals[int(libraries[0])]))
        composed, class_laws = _blank_chain(len(sites), len(rows), n_classes)
        for library in libraries:
            local = np.flatnonzero(self.library[rows] == library)           # positions within the batch
            bypassed = self._bypassed(rows[local], first, last)
            deep[local[bypassed]] = True
            shallow = local[~bypassed]
            if len(shallow):
                part, law = chain(rows[shallow], self.survivals[library])
                composed[:, shallow] = part
                if laws:
                    class_laws[:, shallow] = law
        return result(composed, class_laws)

    def without_sharing(self, samples) -> np.ndarray:
        """bool[n]: the samples of the batch ``samples`` whose library has no read sharing (survival zero at every
        gap, ReadSurvival.carry_bp None): their chain is memoryless, each operator row the next site's class law."""
        memoryless = np.array([law.carry_bp is None for law in self.survivals], dtype=bool)
        return memoryless[np.asarray(self.library[samples], dtype=np.int64)]

    def foreign_depth(self, rows) -> np.ndarray:
        """float64[n]: the Poisson mean foreign depth m = 2 share covering of the samples ``rows`` (an index array or a
        slice), attenuated continuously by ``1 - contamination_weights`` (zero when fully QC-A corrected; D08-02)."""
        depth = 2.0 * self.sample_read_share[rows] * self.covering[rows] * (1.0 - self.contamination_weights[rows])
        return depth

    def foreign_counts(self, rows, sites) -> np.ndarray:
        """float64[n, L, 2]: the REF/ALT counts the foreign class's donor ratios read for the samples ``rows`` (an
        index array or a slice) at contig columns ``sites``: zero for fully QC-A corrected rows (foreign_depth == 0),
        whose ratios are then 1 at every site, as for an uncovered row."""
        index = np.arange(self.counts.shape[0])[rows] if isinstance(rows, slice) else np.asarray(rows)
        sites = np.asarray(sites)
        if (isinstance(self.counts, np.ndarray) and self.counts.dtype == np.int32 and self.counts.ndim == 3
                and self.counts.flags.c_contiguous and index.ndim == 1 and np.issubdtype(index.dtype, np.integer)
                and sites.ndim == 1 and np.issubdtype(sites.dtype, np.integer)
                and (not len(index) or 0 <= index.min() <= index.max() < self.counts.shape[0])
                and (not len(sites) or 0 <= sites.min() <= sites.max() < self.counts.shape[1])):
            # only the selected rows and columns are read, in parallel over samples and site blocks
            counts = np.empty((len(index), len(sites), self.counts.shape[2]))
            with bounded_team(len(index) * -(-len(sites) // COUNT_BLOCK_SITES)):
                _gather_counts(self.counts, np.require(index, dtype=np.int64, requirements=("C", "W")),
                               np.require(sites, dtype=np.int64, requirements=("C", "W")), counts)
        else:
            # a slice of rows is a view and an index array is gathered with the sites: only the selected columns are
            # copied
            picked = self.counts[rows][:, sites] if isinstance(rows, slice) else self.counts[np.ix_(rows, sites)]
            counts = np.ascontiguousarray(picked, dtype=np.float64)
        counts[self.contamination_weights[rows] >= 1.0] = 0.0
        return counts

    def _foreign_survival(self, rows, sites):
        """(float64[n, L] each sample's library's read survival over the gap to the previous selected site, 1 at the
        first; float64[n] its loss)."""
        rows = np.asarray(rows, dtype=np.int64)
        sites = np.asarray(sites, dtype=np.int64)
        survival = np.empty((len(rows), len(sites)), dtype=np.float64)
        loss = np.empty(len(rows), dtype=np.float64)
        if len(rows) == 0:
            return survival, loss
        library_ids = self.library[rows]
        if len(sites) == 0:
            for library in np.unique(library_ids):
                loss[library_ids == library] = self.survivals[int(library)].loss
            return survival, loss
        gaps = np.diff(self.positions[sites], prepend=self.positions[sites[0]]).astype(np.float64)
        for library in np.unique(library_ids):
            use = library_ids == library
            model = self.survivals[int(library)]
            survival[use] = model.survival(gaps)
            loss[use] = model.loss
        survival[:, 0] = 1.0
        return survival, loss

    def chain_parts(self, sites, samples, columns=None):
        """(deep bool[n], class operators float64[L, n, W, W], class laws float64[L, n, W]) of the batch's read chain at
        the selected contig columns: site_parts' own classes, and with a foreign share the foreign class as the last
        class (read_operator.foreign_chain). W is the width of the builder's read matrices."""
        deep, composed, laws, _ = self.site_parts(sites, samples, columns)
        if not self.foreign_read_share or composed.shape[2] == 1 or not len(composed):
            return deep, composed, laws
        contig = contig_columns(np.asarray(sites, dtype=np.int64), columns)
        if isinstance(samples, slice):
            start, stop, step = samples.indices(self.counts.shape[0])
            rows = np.arange(start, stop, step, dtype=np.int64)
        else:
            rows = np.asarray(samples, dtype=np.int64)
        depth = self.foreign_depth(rows)
        survival, _ = self._foreign_survival(rows, contig)
        return (self._operator_bypass(rows, deep), *foreign_chain(composed, laws, survival, depth))

    def _build_own_tape(self, rows, sites, gl, observed, alt_rows, epsilon, starts, stops,
                        miss, homozygote_factor, is_override):
        op_inputs = self._operator_inputs(
            rows, sites, gl, observed, alt_rows, epsilon, starts, stops, miss, homozygote_factor,
        )
        gamma_weight = self.gamma_weights(rows, op_inputs[12])
        if bool(np.any(gamma_weight)) and op_inputs[8].size == 0:
            op_inputs = (*op_inputs[:8], self.foreign_counts(rows, sites), *op_inputs[9:])
        return site_tape(
            *op_inputs, het_q=self.heterozygote[rows], het_inv=self.het_inverse,
            apply_gamma=gamma_weight > 0.0, is_override=is_override, gamma_weight=gamma_weight,
        )

    def _operator_inputs(self, rows, sites, gl, observed, alt_rows, epsilon, starts, stops, miss=None,
                         homozygote_factor=0.0):
        rows = np.asarray(rows, dtype=np.int64)
        sites = np.asarray(sites, dtype=np.int64)
        deep, transition, law, class_lik, _ = self._site_parts_with_loss(rows, sites)
        depth = self.foreign_depth(rows)
        op_bypass = self._operator_bypass(rows, deep)
        counts = np.empty((0, 0, 0))
        loss = np.empty(0)
        chain = None
        if self.foreign_read_share:
            # every batch of a builder with a foreign share carries the class (one width for all its consumers); a
            # sample without foreign depth never enters it
            counts = self.foreign_counts(rows, sites)
            survival, loss = self._foreign_survival(rows, sites)
            chain = foreign_chain(transition, law, survival, depth)
        background = background_likelihoods(gl, gather_laws(self.cohort, sites, rows))
        return ((transition, law, class_lik), observed, alt_rows, gl, background, epsilon, starts, stops,
                counts, self.error_rate[rows], loss, depth, op_bypass, self.allele_misread, chain, miss, homozygote_factor)

    def _unit_batch(self, rows, contig):
        """Whether the batch ``rows`` over the contig columns ``contig`` is returned with one class (unit_batches and
        every sample bypassing the full read operator; D08-07)."""
        if not (self.unit_batches and len(rows) > 0 and len(contig) > 0):
            return False
        deep = self._bypassed(rows, int(contig[0]), int(contig[-1]) + 1)
        return bool(self._operator_bypass(rows, deep).all())

    def _bypassed(self, rows, first, last):
        """bool[n]: the samples ``rows`` that bypass the read state over contig columns [first, last): those deep at
        every site (_deep_rows). A library without read sharing does not bypass it."""
        return self._deep_rows(rows, first, last)

    def _deep_rows(self, rows, first, last):
        key = (array_digest(rows), int(first), int(last))
        deep = self._deep.get(key)
        if deep is not None:
            self._deep.move_to_end(key)
            return deep
        deep = reads.deep_count_rows(self.counts, rows, first, last, self.minor, self.parameters.deep_tail)
        nbytes = int(deep.nbytes)
        if nbytes <= _DEEP_CACHE_BYTES:
            while self._deep and self._deep_bytes + nbytes > _DEEP_CACHE_BYTES:
                _, evicted = self._deep.popitem(last=False)
                self._deep_bytes -= int(evicted.nbytes)
            self._deep[key] = deep
            self._deep_bytes += nbytes
        return deep

    def _label_independent(self, rows, sites, survival):
        """(composed operators [L_kept, n, C, C], class laws [L_kept, n, C], class likelihoods [n, L_kept, 4, C],
        conditional depth-HMM loss [n, L_kept]) of the samples ``rows`` (one library, none deep) at the selected
        contig columns ``sites``: cached (class docstring), else computed."""
        return self._cached_parts(rows, sites, survival)

    def _touch_site_entry(self, key: tuple[str, str]) -> None:
        self._part_seq += 1
        od = self._site_entries[key[1]]
        was_oldest = next(iter(od)) == key
        od.move_to_end(key)
        od[key] = self._part_seq
        if was_oldest:
            heapq.heappush(self._site_heap, (next(iter(od.values())), key[1]))
            if len(self._site_heap) > 4 * len(self._site_entries) + 64:
                self._site_heap = [(next(iter(entries.values())), sd) for sd, entries in self._site_entries.items()]
                heapq.heapify(self._site_heap)

    def _cached_parts(self, rows, sites, survival):
        key = (array_digest(rows), array_digest(sites))
        hit = self._parts.get(key)
        if hit is not None:
            self._parts.move_to_end(key)
            self._touch_site_entry(key)
            self._statistics["hits"] += 1
            return hit
        self._statistics["misses"] += 1
        composed, posterior, posterior_kept, covering_depth, local_sites, tables, ref, alt = self._depth_chain(
            rows, sites, survival)
        laws = reads.site_laws_fast(posterior, covering_depth, local_sites, tables)
        class_lik = reads.class_likelihoods_fast(ref, alt, self.error_rate[rows], posterior_kept, tables)
        # Conditional depth-HMM loss E[o / max(n + o, 1) | depth_chain] without 3D temporary allocation (M-B02).
        cond_loss = np.zeros((len(rows), len(sites)), dtype=np.float64)
        if posterior_kept.shape[2] > 1:
            dp_k = (ref + alt).astype(np.float64)
            for offset in range(1, posterior_kept.shape[2]):
                cond_loss += posterior_kept[:, :, offset].T * (float(offset) / (dp_k + float(offset)))
        parts = composed, laws, class_lik, cond_loss
        self._store(key, parts)
        return parts

    def _offset_span(self, first, last, tables):
        """One byte per sample and raw site, keyed by both endpoints of the depth HMM.

        The painting identity fixes depths, library grouping, survival, loss and coverage. Selected
        sites inside this span only affect composition *after* the fit. Batch nmax is immaterial:
        min(depth, nmax - offsets) = min(depth, deep + table_depth_margin) at every site in the batch.
        Resident depth probabilities up to this clamp plus the offsets are independent of table width.
        Recompute with ordinary tables, which use a different floating-point recurrence.
        """
        if tables._resident is None or tables.offsets > np.iinfo(np.uint8).max:
            return None
        key = first, last
        widths = self.offset_support.get(key)
        if widths is None:
            samples = self.counts.shape[0]
            # Include an allowance for the array, index and codec metadata of each disjoint span.
            cost = samples * (last - first) + 512
            if cost > self.offset_cache_bytes:
                return None
            widths = np.zeros((samples, last - first), dtype=np.uint8)
            self.offset_support[key] = widths
            self.offset_cache_bytes -= cost
        return widths

    def _depth_chain(self, rows, sites, survival):
        """(composed operators [L_kept, n, C, C], offset posterior, its kept sites, covering depth, local site
        indices, tables, REF counts, ALT counts at the kept sites) of the samples ``rows`` (one library, none deep) at
        the selected contig columns ``sites``: the depth chain every label-independent part is built from."""
        pilot_width = self._offset_widths[self.library[rows[0]]]
        adaptive = pilot_width > self.parameters.offsets
        parameters = replace(self.parameters, offsets=pilot_width) if adaptive else self.parameters
        first, last = int(sites[0]), int(sites[-1]) + 1
        counts = np.asarray(self.counts[rows, first:last], dtype=np.int64)
        ref, alt = counts[..., 0], counts[..., 1]
        depth = ref + alt
        gaps = np.diff(self.positions[first:last], prepend=self.positions[first]).astype(np.float64)
        covering = self.covering[rows]
        nmax = reads.table_depth(depth, self.minor, parameters)
        if self._depth_cache is None:
            tables = reads.build_tables(gaps, survival, covering, nmax, self.minor, parameters, cache=self._tables,
                                        cache_bytes=self.table_cache_bytes, map_work=self.map_work or threaded_each)
        else:
            tables = self._depth_cache.build(
                gaps, survival, covering, nmax, self.minor, parameters,
                cache_bytes=self.table_cache_bytes, map_work=self.map_work or threaded_each,
            )
        local_sites = np.ascontiguousarray(sites - first)
        if survival.loss == 0.0 and (
            tables._resident is not None or tables._stream is not None or tables._class_stream is not None
        ):
            posterior, operators, covering_depth = reads.observed_depth_operators(depth, tables)
        elif adaptive:
            widths = self._offset_span(first, last, tables)
            # A width is always positive. A zero first column identifies an uncomputed row on
            # partial resume. Refit that entire batch rather than mixing two support grids.
            hit = widths is not None and np.all(widths[rows, 0])

            def save(support):
                widths[rows] = support

            posterior, operators, covering_depth = reads.adaptive_offset_operators(
                depth, covering, survival.loss, tables, self.parameters,
                saved_support=widths[rows] if hit else None,
                save_support=save if widths is not None and widths.flags.writeable and not hit else None,
            )
        else:
            posterior, operators, covering_depth = reads.offset_operators_fast(depth, covering, survival.loss, tables)
        posterior_kept = posterior
        if len(local_sites) == last - first:
            # The depth kernel already writes the identity at site zero.
            # Each kept interval has one edge, so the composed array is the original.
            composed = operators
        else:
            kept = np.zeros(last - first, dtype=bool)
            kept[local_sites] = True
            composed = reads.compose_operators_fast(operators, kept)
            ref, alt, posterior_kept = ref[:, kept], alt[:, kept], posterior[kept]
        del operators
        return composed, posterior, posterior_kept, covering_depth, local_sites, tables, ref, alt

    def _store(self, key, parts):
        size = sum(int(a.nbytes) for a in parts)
        site_key = key[1]
        if size <= self.cache_bytes and self._parts_bytes + size > self.cache_bytes:
            # Evict least recently used entries of other site spans first in O(log C_sites) per eviction.
            skipped: tuple[int, str] | None = None
            while self._parts_bytes + size > self.cache_bytes and self._site_heap:
                oldest_seq, sd = heapq.heappop(self._site_heap)
                od = self._site_entries.get(sd)
                if not od or next(iter(od.values())) != oldest_seq:
                    continue
                if sd == site_key:
                    skipped = (oldest_seq, sd)
                    continue
                old, _ = od.popitem(last=False)
                self._parts_bytes -= sum(int(a.nbytes) for a in self._parts.pop(old))
                self._statistics["evicted"] += 1
                if od:
                    heapq.heappush(self._site_heap, (next(iter(od.values())), sd))
                else:
                    del self._site_entries[sd]
            if skipped is not None:
                heapq.heappush(self._site_heap, skipped)
        if self._parts_bytes + size <= self.cache_bytes:
            self._parts[key] = parts
            self._parts_bytes += size
            self._part_seq += 1
            od = self._site_entries.get(site_key)
            if od is None:
                self._site_entries[site_key] = OrderedDict(((key, self._part_seq),))
                heapq.heappush(self._site_heap, (self._part_seq, site_key))
            else:
                od[key] = self._part_seq
            self._statistics["stored"] += 1
        else:
            self._statistics["uncached"] += 1
