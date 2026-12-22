"""The read state: which homologues a sample's reads come from, carried along the contig by read survival, for
libraries whose reads span many sites (the painting's read state, PaintingParameters.read_classes > 1).

A sequenced molecule covers every site it spans and comes from ONE homologue. With long reads a true heterozygote is
often covered by one homologue's reads for tens of kb, and the sites' genotype likelihoods, multiplied as if
independent, charge that one chance event once per site. This module models the reads' origin instead, from the
per-site REF/ALT counts and the library's measured read sharing alone (no read identities).

Per sample and site of the evidence grid (every called site):
- covering depth N = n + o: the called depth n plus a loss offset o in {0, ..., offsets - 1} (bases of covering reads
  lost to deletions or third-base calls), P(n | N) = Bin(N - n; N, delta);
- the covering split (K1, K2 = N - K1) between the two homologues, tracked by CLASS (split_class_map): the exact
  count of the minor homologue up to ``minor``, the rest 'balanced' (minor = 0: {balanced, homologue 1 only,
  homologue 2 only}); the number of classes 2 * minor + 3 does not depend on depth;
- between consecutive sites d bp apart each covering read survives with probability phi(d) (the library's fitted
  read-length law, fit_survival) and new reads arrive as Poisson(m (1 - phi(d))) per homologue (m: the sample's
  covering depth per homologue); the transitions are conditioned on the covering depths at both sites.
The loss offsets do not depend on the founders, so their posterior comes from the depths alone; the class chain uses
fused per-gap operators averaged over the joint law of the offsets and the source class (``offset_operators_fast``,
``adaptive_offset_operators``) and per-site allele likelihoods averaged over the class-conditional offset posterior
(``class_likelihoods_fast``). Consumers that read a subset of the sites compose the operators over the skipped sites
(``compose_operators_fast``): the chain is defined on the evidence grid, never by looking the survival up at a coarser
grid's gaps. Covering depths at and above the deep bound (deep_depth) are 'balanced' with certainty to
ReadStateParameters.deep_tail: there the class likelihoods take closed forms, and a sample whose every site of a span
is deep bypasses the read state exactly (deep_rows), so neither tables nor per-site work grow with depth.

With no read sharing (phi = 0 at every gap) the class operators' rows are the class law of the next site, and a
chain fed the GL-anchored read factor (painting.read_factor) reduces exactly to independent sites.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import TYPE_CHECKING

import numpy as np
from numba import prange
from scipy.optimize import minimize_scalar, nnls
from scipy.stats import binom, norm, poisson

from ...core.concurrency import live_threads
from ...core.kernels import bounded_team, kernel, overload_table
from ...core.positions import radix_order
from ..painting.parameters import READ_TABLE_CACHE_BYTES
from .depth_tables import DepthSlots, _fill_classes, _fill_depth, _mark_offsets_sites, slot_bytes

if TYPE_CHECKING:
    from ..painting.parameters import ReadStateParameters

__all__ = [
    "ReadSurvival",
    "ReadTables",
    "length_grid",
    "no_survival",
    "fit_survival",
    "split_class_map",
    "split_weights",
    "deep_depth",
    "deep_rows",
    "deep_count_rows",
    "table_depth",
    "table_batch_bytes",
    "survival_bins",
    "build_tables",
    "offset_pilot_width",
    "offset_operators_fast",
    "observed_depth_operators",
    "adaptive_offset_operators",
    "site_laws",
    "compose_operators_fast",
    "split_sums",
    "class_likelihoods_fast",
    "library_groups",
]


@dataclass(frozen=True)
class ReadSurvival:
    """A library's read-length law fitted to its read-sharing curve: phi(d) = E[(L - d)+] / E[L] (the share of a
    site's covering reads that still cover a site d bp away) and the intermittent loss delta (the share of covering
    reads without a called base at a site). ``weights`` >= 0 on ``grid`` (bp): sum_j w_j (l_j - d)+ = (1 - delta)
    phi(d) for the overlap fit, which gives the loss. The read chain is first-order, so every fitted library's
    survival between sites is the memoryless law with mean carry ``carry_bp`` fitted on the same curve: the only law
    whose sharing over a distance does not depend on how many sites lie in between. Status is 'fitted' or 'none'
    (independent sites: survival zero at every gap)."""

    grid: np.ndarray
    weights: np.ndarray
    loss: float                 # intermittent loss used by the model, in [0, maximum_loss]
    status: str
    fitted_loss: float = 0.0    # 1 - the fitted curve at d = 0, unclipped (diagnostic)

    carry_bp: float | None = None

    def survival(self, gap) -> np.ndarray:
        gap = np.asarray(gap, dtype=np.float64)
        if self.carry_bp is None:
            return np.zeros(gap.shape)
        return np.exp(-gap / self.carry_bp)

    def overlap(self, gap) -> np.ndarray:
        """The fitted length mixture's overlap curve (a diagnostic of the fit; the chain uses ``survival``)."""
        gap = np.asarray(gap, dtype=np.float64)
        level = float(self.weights @ self.grid)
        if self.status != "fitted" or level <= 0.0:
            return np.zeros(gap.shape)
        return np.clip(np.maximum(self.grid - gap[..., None], 0.0) @ self.weights / level, 0.0, 1.0)


def length_grid(parameters: ReadStateParameters) -> np.ndarray:
    """float64[J] the survival fit's log-spaced read-length grid (bp)."""
    return np.geomspace(parameters.length_grid_low_bp, parameters.length_grid_high_bp, parameters.length_grid_points)


def no_survival(parameters: ReadStateParameters) -> ReadSurvival:
    """The law of a library without measurable read sharing: phi = 0 at every gap, no loss (independent sites)."""
    grid = length_grid(parameters)
    return ReadSurvival(grid, np.zeros(len(grid)), 0.0, "none")


def _bin_average_overlap(grid, low, high):
    """[K, J] average over d in [low_k, high_k) of (l_j - d)+."""
    length = grid[None, :]
    a, b = low[:, None], high[:, None]
    return np.where(
        length >= b, length - (a + b) / 2.0,
        np.where(length > a, (length - a) ** 2 / (2.0 * np.maximum(b - a, 1e-9)), 0.0),
    )


def structural_bins(sharing) -> int:
    """The lag bins of a contig that hold site pairs (ReadSharing.pairs > 0): every bin any estimate on the contig's
    sites can measure, whatever samples it uses (the pairs depend on the positions only), so a fixed count for the
    all-sample fit and every candidate library split alike, bins unusable in the all-sample estimate included."""
    return int(np.count_nonzero(np.asarray(sharing.pairs) > 0))


def bin_summary(sharing) -> dict:
    """A ReadSharing record's detection statistic: dict(max_z: the largest usable lag bin's excess / SE (nan without
    usable bins), bin_bp: that bin's lag interval [low, high) in bp (None without usable bins), usable: usable_bins)."""
    excess = np.asarray(sharing.excess, dtype=np.float64)
    error = np.asarray(sharing.standard_error, dtype=np.float64)
    edges = np.asarray(sharing.edges, dtype=np.int64)
    usable = np.isfinite(excess) & np.isfinite(error) & (error > 0)
    if not usable.any():
        return dict(max_z=float("nan"), bin_bp=None, usable=0)
    z = np.where(usable, excess / np.where(usable, error, 1.0), -np.inf)
    k = int(np.argmax(z))
    return dict(max_z=float(z[k]), bin_bp=(int(edges[k]), int(edges[k + 1])), usable=int(usable.sum()))


def strongest_bin(sharing) -> float:
    """The largest usable lag bin's excess / standard error of a ReadSharing record (nan without usable bins): the
    detection statistic a fit compares with z* (bin_summary's max_z)."""
    return bin_summary(sharing)["max_z"]


def near_detection_edge(strength: float, z: float) -> bool:
    """Whether a statistic (a library's largest excess / SE, or a candidate split's contrast) lies within a factor
    of two of the detection threshold z* on either side (z* / 2 <= strength <= 2 z*): the decision it makes is
    close to the detection edge."""
    return bool(np.isfinite(strength) and 0.5 * float(z) <= float(strength) <= 2.0 * float(z))


def _smoothstep(val: float) -> float:
    """Monotone C^1 cubic smoothstep clamped to [0, 1]."""
    s = min(max(float(val), 0.0), 1.0)
    return s * s * (3.0 - 2.0 * s)


def _blend_survival(pool: ReadSurvival, child: ReadSurvival, weight: float, parameters: ReadStateParameters) -> ReadSurvival:
    """Smoothly shrink a split library's survival law toward its parent pooled law by ``weight in [0, 1]`` (D03-10)."""
    w = min(max(float(weight), 0.0), 1.0)
    if w >= 1.0:
        return child
    if w <= 0.0:
        return pool
    c_pool = 0.0 if pool.carry_bp is None else float(pool.carry_bp)
    c_child = 0.0 if child.carry_bp is None else float(child.carry_bp)
    c_blend = (1.0 - w) * c_pool + w * c_child
    if c_blend <= 0.0:
        return no_survival(parameters)
    l_blend = float(min(max((1.0 - w) * float(pool.loss) + w * float(child.loss), 0.0), parameters.maximum_loss))
    fl_blend = float((1.0 - w) * float(pool.fitted_loss) + w * float(child.fitted_loss))
    w_blend = (1.0 - w) * np.asarray(pool.weights, dtype=np.float64) + w * np.asarray(child.weights, dtype=np.float64)
    return ReadSurvival(child.grid, w_blend, l_blend, "fitted", fl_blend, carry_bp=c_blend)


def candidate_splits(samples: int, parameters: ReadStateParameters) -> int:
    """The most candidate library splits library_groups can physically perform on one contig: capped by both
    ``2 ** library_levels - 1`` and ``max(0, samples // library_minimum_samples - 1)`` so the split count
    steps by 1 at ``2 * library_minimum_samples`` instead of jumping straight from 0 to 3 (D03-09)."""
    min_s = int(parameters.library_minimum_samples)
    if min_s <= 0 or int(samples) < 2 * min_s:
        return 0
    return min(2 ** int(parameters.library_levels) - 1, max(0, int(samples) // min_s - 1))


def family_tests(bins, splits: int) -> int:
    """M, the run's read-sharing tests: every one-sided lag-bin test the detection can make. Per analysed contig
    (``bins``: its structural_bins) the all-sample fit tests each bin once, and each of at most ``splits`` candidate
    library splits (candidate_splits) tests each bin four times: the two parts' difference in both directions and
    each part's own fit. A bound fixed before any test is read (never only the tests that survived a screen), so z*
    does not depend on which splits are accepted."""
    return int(sum(int(b) for b in bins)) * (1 + 4 * int(splits))


def family_z(alpha: float, tests: int) -> float:
    """z* = Phi^-1(1 - alpha / M): the one-sided per-test threshold of a family-wise error ``alpha`` over ``tests``
    tests (Bonferroni)."""
    return float(norm.isf(float(alpha) / max(int(tests), 1)))


def median_evidence_gap(positions):
    return float(np.median(np.diff(positions))) if len(positions) > 1 else None


def _carry_length(low, high, excess, error, level):
    """Fit the bin-averaged exponential with a fixed zero-lag level in log length."""
    span = high - low

    def squared_error(log_length):
        length = np.exp(log_length)
        model = level * np.exp(-low / length) * (-np.expm1(-span / length)) / (span / length)
        residual = (excess - model) / error
        return float(residual @ residual)

    # The prototype bounds bracket the measured lag range and allow an effectively flat survival curve.
    fit = minimize_scalar(squared_error, bounds=(math.log(10.0), math.log(1e8)), method="bounded")
    return math.exp(fit.x)


def fit_survival(sharing, parameters: ReadStateParameters, z: float) -> ReadSurvival:
    """Fit the read-length law to a ReadSharing record (science.evidence.read_sharing): every measured lag bin's signed
    estimate (``excess``) weighted by its delete-one-sample jackknife standard error, each bin's model value the
    average of (l - d)+ over its lags, non-negative least squares on the length grid. Bins beyond the published reach
    are measured too and enter as measured (the reach is a reporting limit, not zero overlap). The diagnostic fitted_loss is
    one minus the unscaled curve at zero. Fit the carry at the clipped loss, then scale the loss, carry and
    mixture weights by the smooth detection weight. The normalised overlap cancels the common weight.
    A library below detection has no survival.
    """
    edges = np.asarray(sharing.edges, dtype=np.float64)
    excess = np.asarray(sharing.excess, dtype=np.float64)
    error = np.asarray(sharing.standard_error, dtype=np.float64)
    usable = np.isfinite(excess) & np.isfinite(error) & (error > 0)
    none = no_survival(parameters)
    z_f = float(z)
    if usable.sum() < parameters.minimum_sharing_bins:
        return none
    max_z = float(np.max(excess[usable] / error[usable]))
    if not (max_z > z_f):
        return none
    # Smooth empirical-Bayes shrinkage across max_z in [z, 1.5 * z] eliminates the hard 0 -> full carry_bp cliff
    # while preserving exact no_survival for max_z <= z and exact unshrunk carry_bp for max_z >= 1.5 * z (D03-09).
    w_det = _smoothstep((max_z - z_f) / max(0.5 * z_f, 1.0))
    grid = length_grid(parameters)
    design = _bin_average_overlap(grid, edges[:-1][usable], edges[1:][usable])
    weight = 1.0 / error[usable]
    fitted, _ = nnls(design * weight[:, None], excess[usable] * weight)
    level = float(fitted @ grid)
    if level <= 0.0:
        return none
    # the model needs a probability: a fitted level above one (loss below zero, sampling noise on short-read libraries)
    # means no measurable loss; the unclipped value is reported (fitted_loss)
    raw_loss = float(min(max(1.0 - level, 0.0), parameters.maximum_loss))
    raw_carry = refit_carry(sharing, raw_loss)
    eff_carry = float(w_det * raw_carry)
    if eff_carry <= 0.0:
        return none
    eff_loss = float(w_det * raw_loss)
    eff_fitted = fitted * w_det
    return ReadSurvival(grid, eff_fitted, eff_loss, "fitted", 1.0 - level, carry_bp=eff_carry)


def refit_carry(sharing, loss: float) -> float:
    """The memoryless carry length (bp) fitted on a library's read-sharing curve with the zero-lag level fixed at 1 -
    ``loss``: fit_survival's carry, and the refit after check_zero_loss corrects the loss (read_loss)."""
    edges = np.asarray(sharing.edges, dtype=np.float64)
    excess = np.asarray(sharing.excess, dtype=np.float64)
    error = np.asarray(sharing.standard_error, dtype=np.float64)
    use = np.isfinite(excess) & np.isfinite(error) & (error > 0) & (np.asarray(sharing.pairs) > 0)
    return _carry_length(edges[:-1][use], edges[1:][use], excess[use], error[use], 1.0 - float(loss))


def split_class_map(nmax: int, minor: int) -> tuple[np.ndarray, int]:
    """cls[N, K1]: class of the covering split (K1, N - K1). 0 = 'balanced': equal splits (empty coverage included) or
    both counts above ``minor``; 1 + j = homologue 2 is the minor one with exactly j <= minor reads (fewer than
    homologue 1's); minor + 2 + j = homologue 1 is the minor one with exactly j reads. One permutation
    (painting.read_factor.swap_classes) exchanges the homologues at every depth; minor = 0 gives {balanced, homologue 1
    only, homologue 2 only}. Returns (cls, number of classes)."""
    n_classes = 2 * minor + 3
    cls = np.full((nmax + 1, nmax + 1), -1, dtype=np.int64)
    for total in range(nmax + 1):
        for first in range(total + 1):
            second = total - first
            if first == second or (first > minor and second > minor):
                cls[total, first] = 0
            elif second < first:
                cls[total, first] = 1 + second
            else:
                cls[total, first] = minor + 2 + first
    return cls, n_classes


def split_weights(nmax: int, cls: np.ndarray, n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    """(within[N, K1], law[N, C]): the split's law Bin(K1; N, 1/2) renormalised within its class, and P(class | N)."""
    counts = np.arange(nmax + 1)
    law = np.where(counts[None, :] <= counts[:, None], binom.pmf(counts[None, :], counts[:, None], 0.5), 0.0)
    within = np.zeros_like(law)
    class_law = np.zeros((nmax + 1, n_classes))
    for total in range(nmax + 1):
        first = np.arange(total + 1)
        member = cls[total, first]
        mass = np.bincount(member, weights=law[total, first], minlength=n_classes)
        within[total, first] = law[total, first] / mass[member]
        class_law[total] = mass
    return within, class_law


@lru_cache(maxsize=256)
def _split_law(nmax: int, minor: int) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    cls, n_classes = split_class_map(nmax, minor)
    within, law = split_weights(nmax, cls, n_classes)
    return cls, n_classes, within, law


def _split_tables(nmax: int, minor: int) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    """(cls, n_classes, within, law) of split_class_map and split_weights at (nmax, minor): the same arrays, computed
    once per process (their Python loops hold the GIL that concurrent window and batch threads share) and copied for
    each caller, which owns its arrays."""
    cls, n_classes, within, law = _split_law(int(nmax), int(minor))
    return cls.copy(), n_classes, within.copy(), law.copy()


def survivor_laws(survival: float, nmax: int) -> np.ndarray:
    """float64[nmax + 1, nmax + 1]: row K is the survivors' law Bin(K, survival) of covering depth K (zero beyond K),
    the rows that depth_table and class_table convolve with the arrivals (a function of the survival alone: one set
    serves every arrival depth)."""
    counts = np.arange(nmax + 1)
    return binom.pmf(counts, counts[:, None], survival)


def deep_depth(minor: int, deep_tail: float) -> int:
    """The smallest covering depth N at which, under a 50:50 split, either homologue holding <= minor reads has
    probability below ``deep_tail``: from there on the split class is 'balanced' with certainty to that precision (at
    1e-12: minor 0, 1, 2 give 41, 47, 52). Fixed, so neither tables nor per-site work grow with sequencing depth."""
    if deep_tail <= 0.0:
        raise ValueError(f"deep_tail must be strictly positive, got {deep_tail}")
    n = 1
    while 2.0 * sum(math.comb(n, k) for k in range(minor + 1)) * 0.5 ** n >= deep_tail:
        n += 1
    return n


def deep_rows(depth: np.ndarray, minor: int, deep_tail: float) -> np.ndarray:
    """bool[S]: samples whose EVERY site of the span (called depths [S, L]) is at or above deep_depth, so that N >= n >=
    deep holds everywhere and the read state is 'balanced' throughout: the exact condition for bypassing the read
    state (a low-depth island inside a high-mean sample keeps it)."""
    depth = np.asarray(depth)
    if depth.ndim != 2 or depth.shape[1] == 0:
        return np.zeros(depth.shape[0] if depth.ndim else 0, dtype=bool)
    return depth.min(axis=1) >= deep_depth(minor, deep_tail)


@kernel(overloads="i32[3]:?, i64[1], i64*2, i64[1]", cache=True, parallel=True, nogil=True)
def _minimum_depth(counts, rows, first, last, out):
    """out[i]: the smallest called depth (REF + ALT, int64) of sample rows[i] over contig columns [first, last), in
    parallel over the samples."""
    for i in prange(len(rows)):
        r = rows[i]
        smallest = np.int64(counts[r, first, 0]) + np.int64(counts[r, first, 1])
        for t in range(first + 1, last):
            depth = np.int64(counts[r, t, 0]) + np.int64(counts[r, t, 1])
            if depth < smallest:
                smallest = depth
        out[i] = smallest


def deep_count_rows(counts: np.ndarray, rows: np.ndarray, first: int, last: int, minor: int,
                    deep_tail: float) -> np.ndarray:
    """deep_rows of the samples ``rows`` over contig columns [first, last) of the REF/ALT counts int32[N, L, 2]
    (the same values: deep_rows(counts[rows, first:last].sum(axis=2), ...)), the depths' minima in parallel on the
    calling thread's Numba team without gathering the span; other count arrays take deep_rows itself."""
    rows = np.asarray(rows)
    if not (isinstance(counts, np.ndarray) and counts.dtype == np.int32 and counts.ndim == 3
            and counts.flags.c_contiguous and rows.ndim == 1 and np.issubdtype(rows.dtype, np.integer)
            and 0 <= first < last <= counts.shape[1]
            and (not len(rows) or 0 <= rows.min() <= rows.max() < counts.shape[0])):
        return deep_rows(np.asarray(counts[rows, first:last]).sum(axis=2), minor, deep_tail)
    smallest = np.empty(len(rows), dtype=np.int64)
    with bounded_team(len(rows)):
        _minimum_depth(counts, np.require(rows, dtype=np.int64, requirements=("C", "W")), int(first), int(last), smallest)
    return smallest >= deep_depth(minor, deep_tail)


def table_depth(depth: np.ndarray, minor: int, parameters: ReadStateParameters) -> int:
    """Covering-depth range of the tables: the deepest called site + offsets + table_depth_margin (at least
    table_minimum_depth), capped at the deep bound + offsets + table_depth_margin (FIXED, so neither tables nor per-site
    work grow with sequencing depth). Every site below the deep bound is then represented at its physical covering
    depths n + o in laws, operators and allele likelihoods alike; a deep site (n >= deep_depth) is clamped only to
    covering depths where its class is 'balanced' to deep_tail, as its closed-form likelihood assumes."""
    extra = parameters.offsets + parameters.table_depth_margin
    cap = deep_depth(minor, parameters.deep_tail) + extra
    if depth.size == 0:
        return min(parameters.table_minimum_depth, cap)
    return int(min(max(parameters.table_minimum_depth, int(np.max(depth)) + extra), cap))


@dataclass(frozen=True)
class ReadTables:
    """Survival and depth bins of one sample batch with their depth and class tables, and the model's discretisation
    (offsets, the deep covering depth, the loss bound)."""

    survival_bin: np.ndarray        # int64[L] per gap (entry 0 unused)
    depth_bin: np.ndarray           # int64[S] per sample
    nmax: int
    minor: int
    depth: dict                     # survival bin -> float64[D, N, N'] (D depth bins)
    classes: dict                   # survival bin -> float64[D, N, N', C, C]
    offsets: int                    # loss offsets o in {0, ..., offsets - 1}
    deep: int                       # deep_depth(minor, deep_tail)
    maximum_loss: float
    effective_covering: np.ndarray  # rounded and floored per-homologue means by depth bin
    # (survival bins int64[B] ascending, depth tables [D, B, N, N'], class tables [D, B, N, N', C, C]): the same tables
    # in one array each, depth value first (``depth`` and ``classes`` are views of them): a sample's tables are one
    # contiguous slice, read by the kernels without a copy (_stacked_tables)
    stacked: tuple | None = None
    # Optional (n_depths, batch_depth_bins, slice_builder) when the full stacked batch exceeds budget.
    _stream: tuple | None = None
    # Optional (n_survivals, batch_survival_bins, class_slice_builder) when a single depth bin exceeds budget.
    _class_stream: tuple | None = None
    # Private to a managed painting builder. The class table is populated on
    # demand, after the forward/backward pilot has selected the offset support.
    _resident: DepthSlots | None = None
    # Continuous bilinear bracketing bins and weights for survival and covering depth (D03-16).
    survival_bin_hi: np.ndarray | None = None
    survival_weight_hi: np.ndarray | None = None
    depth_bin_hi: np.ndarray | None = None
    depth_weight_hi: np.ndarray | None = None


def _survival_bracket(
    gaps: np.ndarray, survival: ReadSurvival, parameters: ReadStateParameters
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return bracketing integer survival bins ``(b_lo, b_hi)`` and exact linear weight ``w_hi in [0, 1]``
    such that ``(1 - w_hi) * f(b_lo) + w_hi * f(b_hi) == phi`` (D03-16)."""
    phi = np.asarray(survival.survival(gaps), dtype=np.float64)
    clipped_turn = np.clip(1.0 - phi, parameters.survival_floor, 1.0)
    log_step = math.log(parameters.survival_step)
    coord = np.log(clipped_turn) / log_step
    b_lo = np.floor(coord).astype(np.int64)
    b_hi = np.ceil(coord).astype(np.int64)
    f_lo = 1.0 - np.minimum(parameters.survival_step ** b_lo.astype(np.float64), 1.0)
    f_hi = 1.0 - np.minimum(parameters.survival_step ** b_hi.astype(np.float64), 1.0)
    f_target = 1.0 - clipped_turn
    span = f_lo - f_hi
    w_hi = np.where((b_hi > b_lo) & (span > 0.0), np.clip((f_lo - f_target) / np.where(span > 0.0, span, 1.0), 0.0, 1.0), 0.0)
    # Snap tiny floating-point dust near exact grid bins to 0/1 for zero extra lookup overhead on grid points.
    w_hi = np.where(w_hi <= 1e-12, 0.0, np.where(w_hi >= 1.0 - 1e-12, 1.0, w_hi))
    b_lo = np.where(w_hi >= 1.0, b_hi, b_lo)
    b_hi = np.where(w_hi <= 0.0, b_lo, b_hi)
    w_hi = np.where(b_hi == b_lo, 0.0, w_hi)
    if len(b_lo):
        b_lo[0] = b_hi[0] = 0
        w_hi[0] = 0.0
    return b_lo, b_hi, w_hi


def _depth_bracket(covering: np.ndarray, parameters: ReadStateParameters) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return bracketing integer depth keys ``(d_lo, d_hi)`` and exact linear weight ``w_hi in [0, 1]``
    such that ``(1 - w_hi) * mean(d_lo) + w_hi * mean(d_hi) == max(covering, minimum_arrival_depth)`` (D03-16)."""
    cov = np.maximum(np.asarray(covering, dtype=np.float64), float(parameters.minimum_arrival_depth))
    step = float(parameters.depth_step)
    coord = cov / step
    d_lo = np.floor(coord).astype(np.int64)
    d_hi = np.ceil(coord).astype(np.int64)
    m_lo = np.maximum(d_lo.astype(np.float64) * step, float(parameters.minimum_arrival_depth))
    m_hi = np.maximum(d_hi.astype(np.float64) * step, float(parameters.minimum_arrival_depth))
    span = m_hi - m_lo
    w_hi = np.where((d_hi > d_lo) & (span > 0.0), np.clip((cov - m_lo) / np.where(span > 0.0, span, 1.0), 0.0, 1.0), 0.0)
    w_hi = np.where(w_hi <= 1e-12, 0.0, np.where(w_hi >= 1.0 - 1e-12, 1.0, w_hi))
    d_lo = np.where(w_hi >= 1.0, d_hi, d_lo)
    d_hi = np.where(w_hi <= 0.0, d_lo, d_hi)
    w_hi = np.where(d_hi == d_lo, 0.0, w_hi)
    return d_lo, d_hi, w_hi


class DepthCache:
    """One read builder's table slots. A returned batch is borrowed until the next build.

    The caller consumes the batch immediately in _fit_offsets and site laws.
    Its stacked arrays use slot numbers instead of copying tables into sample
    order. Other callers of build_tables keep independent, fully populated
    tables and their ordinary dictionary views.
    """

    def __init__(self, covering: np.ndarray, parameters: ReadStateParameters):
        d_lo, d_hi, _ = _depth_bracket(covering, parameters)
        self._limit = len(np.unique(np.concatenate((d_lo, d_hi))))
        self._slots: DepthSlots | None = None
        self._grid: tuple | None = None

    @property
    def nbytes(self) -> int:
        return 0 if self._slots is None else self._slots.nbytes

    def build(self, gaps, survival, covering, nmax, minor, parameters, *, cache_bytes, map_work):
        budget = max(0, min(int(cache_bytes), READ_TABLE_CACHE_BYTES))
        width = int(nmax) + 1
        count = 2 * int(minor) + 3
        d_lo, d_hi, d_w = _depth_bracket(covering, parameters)
        depths = np.unique(np.concatenate((d_lo, d_hi)))
        idx_lo = np.searchsorted(depths, d_lo)
        idx_hi = np.searchsorted(depths, d_hi)
        means = np.maximum(depths * parameters.depth_step, parameters.minimum_arrival_depth)
        b_lo, b_hi, b_w = _survival_bracket(gaps, survival, parameters)
        # The physical turnover grid has a fixed number of possible bins. Sort
        # just the occupied bin IDs, never all chromosome sites.
        order = np.asarray(sorted(set(b_lo[1:]).union(set(b_hi[1:]))), dtype=np.int64)
        grid = minor, parameters.survival_step, parameters.depth_step, parameters.minimum_arrival_depth
        if not len(order) or not len(depths):
            self._slots = None
            return build_tables(
                gaps, survival, covering, nmax, minor, parameters, cache_bytes=0,
                map_work=map_work, max_table_bytes=max(1, budget),
            )
        # cls, within, law, split and ordered grid, in addition to the slots.
        fixed = order.nbytes + 16 * width * (width + count)
        capacity = min(self._limit, max(0, budget - fixed) // slot_bytes(width, count, len(order)))
        need_extra = 1 if bool(np.any(idx_hi != idx_lo)) else 0
        deep_bound = deep_depth(minor, parameters.deep_tail)
        offsets_i = int(parameters.offsets)
        max_loss = float(parameters.maximum_loss)

        # Case A: all distinct depth keys of this batch fit in resident DepthSlots.
        if capacity >= len(depths):
            if (
                self._slots is None or self._grid != grid or self._slots.nbytes > budget
                or len(self._slots.law) < width or len(self._slots.means) < len(depths)
                or not np.array_equal(self._slots.order, order)
            ):
                # Drop the old allocation before reserving a larger table.
                self._slots = None
                self._slots = DepthSlots(order, _split_tables(int(nmax), int(minor)), capacity)
                self._grid = grid
            slots = self._slots
            loaded = slots.load(depths, means, parameters.survival_step)
            sample_slots_lo = loaded[idx_lo]
            sample_slots_hi = loaded[idx_hi]
            return ReadTables(
                b_lo, sample_slots_lo, nmax, minor, {}, {}, offsets_i,
                deep_bound, max_loss, slots.means,
                (slots.order, slots.both, slots.transitions), _resident=slots,
                survival_bin_hi=b_hi, survival_weight_hi=b_w, depth_bin_hi=sample_slots_hi, depth_weight_hi=d_w,
            )

        # Case B: fewer slots fit than distinct depth keys, but at least 1 + need_extra slots fit ->
        # stream depth slices reusing one bounded DepthSlots instead of falling back to dense build_tables (F195).
        if capacity >= 1 + need_extra:
            if (
                self._slots is None or self._grid != grid or self._slots.nbytes > budget
                or len(self._slots.law) < width or len(self._slots.means) < capacity
                or not np.array_equal(self._slots.order, order)
            ):
                self._slots = None
                self._slots = DepthSlots(order, _split_tables(int(nmax), int(minor)), capacity)
                self._grid = grid
            slots = self._slots
            batch_d = max(1, capacity - need_extra)

            def build_resident_slice(
                d0: int,
                d1: int,
                local_lo: np.ndarray,
                local_hi: np.ndarray | None = None,
                local_w: np.ndarray | None = None,
            ) -> ReadTables:
                d_end = min(
                    len(depths),
                    max(d1, int(local_hi.max()) + d0 + 1) if (local_hi is not None and len(local_hi)) else d1,
                )
                loaded = slots.load(depths[d0:d_end], means[d0:d_end], parameters.survival_step)
                sub_lo = loaded[local_lo]
                sub_hi = loaded[local_hi] if local_hi is not None else sub_lo
                return ReadTables(
                    b_lo, sub_lo, nmax, minor, {}, {}, offsets_i,
                    deep_bound, max_loss, slots.means,
                    (slots.order, slots.both, slots.transitions), _resident=slots,
                    survival_bin_hi=b_hi, survival_weight_hi=b_w, depth_bin_hi=sub_hi, depth_weight_hi=local_w,
                )

            return ReadTables(
                b_lo, idx_lo, nmax, minor, {}, {}, offsets_i,
                deep_bound, max_loss, means, None,
                _stream=(len(depths), batch_d, build_resident_slice),
                survival_bin_hi=b_hi, survival_weight_hi=b_w, depth_bin_hi=idx_hi, depth_weight_hi=d_w,
            )

        # Case C: ultra-tight budget (< 1 full-order DepthSlot, including budget == 0) ->
        # stream depth slices (1 + need_extra slots) with lazy bin-chunked DepthSlots class materialisation,
        # avoiding O(nmax^4) dense build_tables while staying within minimal transient RAM (F195 / F211).
        self._slots = None
        cls_arr, _, within_arr, law_arr = _split_tables(int(nmax), int(minor))
        split_arr = np.full((width, count), -1, dtype=np.int64)
        tot_idx, fst_idx = np.tril_indices(width)
        split_arr[tot_idx, cls_arr[tot_idx, fst_idx]] = fst_idx
        survival_all = np.array([1.0 - min(parameters.survival_step ** float(b), 1.0) for b in order], dtype=np.float64)
        d_slots = 1 + need_extra
        depth_only_bytes = d_slots * len(order) * width * width * 16
        per_bin_cls_bytes = d_slots * width * width * (8 * count * count + 1)
        batch_b = max(1, min(len(order), max(0, budget - fixed - depth_only_bytes) // max(1, per_bin_cls_bytes)))

        def build_lazy_slice(
            d0: int,
            d1: int,
            local_lo: np.ndarray,
            local_hi: np.ndarray | None = None,
            local_w: np.ndarray | None = None,
        ) -> ReadTables:
            d_end = min(
                len(depths),
                max(d1, int(local_hi.max()) + d0 + 1) if (local_hi is not None and len(local_hi)) else d1,
            )
            n_loc = d_end - d0
            loc_means = np.ascontiguousarray(means[d0:d_end], dtype=np.float64)
            single = np.empty((n_loc, len(order), width, width), dtype=np.float64)
            both = np.empty((n_loc, len(order), width, width), dtype=np.float64)
            flags_d = np.empty((n_loc, len(order), width, width), dtype=np.uint8)
            slot_ids = np.arange(n_loc, dtype=np.int64)
            with bounded_team(n_loc * len(order)):
                _fill_depth(slot_ids, survival_all, loc_means, single, both, flags_d)
            del flags_d

            def build_lazy_class_slice(b0, b1, sites_chunk=None, cdepth=None, sindex=None, sindex_hi=None,
                                       sweight=None, dbin_loc=None, dbin_hi_loc=None, dweight_loc=None, support=None):
                b_end = min(len(order), b1 + 1)
                nb_loc = b_end - b0
                s_slice = np.ascontiguousarray(single[:, b0:b_end])
                b_slice = np.ascontiguousarray(both[:, b0:b_end])
                flags_c = np.zeros((n_loc, nb_loc, width, width), dtype=np.uint8)
                ctab_c = np.empty((n_loc, nb_loc, width, width, count, count), dtype=np.float64)
                if sites_chunk is not None:
                    with bounded_team(n_loc):
                        _mark_offsets_sites(
                            cdepth, sindex, sindex_hi, dbin_loc, dbin_hi_loc, sweight, dweight_loc,
                            support, sites_chunk, int(b0), flags_c,
                        )
                else:
                    flags_c[:] = 1
                with bounded_team(n_loc * nb_loc):
                    _fill_classes(s_slice, b_slice, cls_arr, within_arr, law_arr, split_arr, slot_ids, flags_c, ctab_c)
                return ctab_c

            return ReadTables(
                b_lo, local_lo, nmax, minor, {}, {}, offsets_i,
                deep_bound, max_loss, loc_means, (order, both, None),
                _class_stream=(len(order), batch_b, build_lazy_class_slice),
                survival_bin_hi=b_hi, survival_weight_hi=b_w, depth_bin_hi=local_hi, depth_weight_hi=local_w,
            )

        return ReadTables(
            b_lo, idx_lo, nmax, minor, {}, {}, offsets_i,
            deep_bound, max_loss, means, None,
            _stream=(len(depths), 1, build_lazy_slice),
            survival_bin_hi=b_hi, survival_weight_hi=b_w, depth_bin_hi=idx_hi, depth_weight_hi=d_w,
        )


# Tables computed per item of build_tables' map (dimension-only: no effect on any value).
TABLE_CHUNK = 16


def _table_chunk(job):
    """[(depth_table, class_table)] of one chunk of (survival, arrivals, nmax, minor) keys sharing nmax and minor,
    with the survivor laws of their survivals (``rows``: survival -> survivor_laws). The convolutions and the class
    lumping run in nogil kernels (_arrival_kernel, _class_tables_kernel): the chunk's Python work is a fixed few
    calls, whatever its keys and depths. The tables are views of the chunk's arrays."""
    keys, rows = job
    nmax, minor = keys[0][2], keys[0][3]
    width, count = nmax + 1, len(keys)
    # One Poisson broadcast for each chunk: the one-homologue means of every key, then the two-homologue means.
    means = np.asarray([key[1] for key in keys])
    arrivals = poisson.pmf(np.arange(width), np.concatenate((means, 2.0 * means))[:, None])
    survivals = {f: i for i, f in enumerate(dict.fromkeys(key[0] for key in keys))}
    laws = np.stack([rows[f] for f in survivals])
    source = np.asarray([survivals[key[0]] for key in keys] * 2, dtype=np.int64)
    transitions = np.empty((2 * count, width, width))            # one homologue per key, then both homologues
    cls, n_classes, within, law = _split_tables(nmax, minor)
    classes = np.empty((count, width, width, n_classes, n_classes))
    with bounded_team(2 * count * width):
        _arrival_kernel(laws, source, arrivals, transitions)
    with bounded_team(count * width):
        _class_tables_kernel(transitions[:count], cls, within, law, classes)
    return list(zip(transitions[count:], classes, strict=True))


def _depth_table_chunk(job):
    """[depth_table] of one chunk without allocating or computing class transition tables."""
    keys, rows = job
    nmax = keys[0][2]
    width, count = nmax + 1, len(keys)
    means = np.asarray([key[1] for key in keys])
    arrivals = poisson.pmf(np.arange(width), (2.0 * means)[:, None])
    survivals = {f: i for i, f in enumerate(dict.fromkeys(key[0] for key in keys))}
    laws = np.stack([rows[f] for f in survivals])
    source = np.asarray([survivals[key[0]] for key in keys], dtype=np.int64)
    transitions = np.empty((count, width, width))
    with bounded_team(count * width):
        _arrival_kernel(laws, source, arrivals, transitions)
    return list(transitions)


def table_batch_bytes(n_depths: int, n_survivals: int, nmax: int, minor: int) -> int:
    """Bytes of the stacked depth and class transition tables for one ``build_tables`` batch."""
    n_classes = 2 * int(minor) + 3
    return max(0, int(n_depths)) * max(0, int(n_survivals)) * (int(nmax) + 1) ** 2 * (1 + n_classes ** 2) * 8


def _held_bytes(cache: dict) -> int:
    """Bytes of the tables and survivor-law rows held in a build_tables cache."""
    return sum(
        value.nbytes if key[0] == "rows" else sum(a.nbytes for a in value)
        for key, value in list(cache.items())
    )


class _LazyBinMap(Mapping):
    """On-demand per-survival-bin view used when a full stacked ``big_classes`` batch exceeds budget."""

    def __init__(self, order, loader):
        self._order = tuple(order)
        self._keys = set(self._order)
        self._loader = loader

    def __getitem__(self, key):
        if key not in self._keys:
            raise KeyError(key)
        return self._loader(key)

    def __iter__(self):
        return iter(self._order)

    def __len__(self):
        return len(self._order)


def _materialize_tables(
    depth_values: np.ndarray,
    order: list,
    nmax: int,
    minor: int,
    parameters: ReadStateParameters,
    cache: dict,
    cache_bytes: int,
    map_work: Callable,
    lock: AbstractContextManager,
    *,
    need_classes: bool = True,
):
    """Build or fetch stacked (depth, classes) arrays for the given ``depth_values`` and ``order`` survival bins."""
    nmax_i, minor_i = int(nmax), int(minor)
    n_classes = 2 * minor_i + 3
    keys = {}
    for b in order:
        f = 1.0 - min(parameters.survival_step ** float(b), 1.0)
        arrivals = [max(j * parameters.depth_step, parameters.minimum_arrival_depth) * (1.0 - f) for j in depth_values]
        keys[b] = [(f, mu, nmax_i, minor_i) for mu in arrivals]
    big_depth = np.empty((len(depth_values), len(order), nmax_i + 1, nmax_i + 1))
    big_classes = (
        np.empty((len(depth_values), len(order), nmax_i + 1, nmax_i + 1, n_classes, n_classes))
        if need_classes
        else None
    )
    depth_by_bin = {b: big_depth[:, i] for i, b in enumerate(order)}
    classes_by_bin = {b: big_classes[:, i] for i, b in enumerate(order)} if big_classes is not None else {}
    slots = {}
    for b, row in keys.items():
        for j, key in enumerate(row):
            slots.setdefault(key, []).append((b, j))

    def place(key, depth, classes):
        for b, j in slots[key]:
            depth_by_bin[b][j] = depth
            if need_classes:
                classes_by_bin[b][j] = classes

    # A table's entries at covering depths N, N' <= nmax do not depend on nmax: the survivor, arrival and split laws
    # are elementwise in the depths, and each entry sums over depths up to max(N, N') only. A cached deeper table of
    # the same (survival, arrivals, minor) therefore serves its leading block, exactly the table built at nmax.
    deepest = (deep_depth(minor_i, parameters.deep_tail) + int(parameters.offsets)
               + int(parameters.table_depth_margin))
    with lock:
        source, missing = {}, []
        for key in slots:
            if key in cache:
                source[key] = key
                continue
            f, mu, depth_limit, key_minor = key
            for deeper in range(depth_limit + 1, deepest + 1):
                if (f, mu, deeper, key_minor) in cache:
                    source[key] = (f, mu, deeper, key_minor)
                    break
            else:
                missing.append(key)
        cached = [key for key in slots if key in source]
        survivals = list(dict.fromkeys(k[0] for k in missing if ("rows", k[0], nmax_i) not in cache))
    laws = list(zip(survivals, map_work(partial(survivor_laws, nmax=nmax_i), survivals), strict=True))
    table_bytes = (nmax_i + 1) ** 2 * (1 + n_classes ** 2) * big_depth.itemsize
    with lock:
        local_rows = {
            k[0]: cache[("rows", k[0], nmax_i)]
            for k in missing
            if ("rows", k[0], nmax_i) in cache
        }
        held = _held_bytes(cache)
        for f, rows in laws:
            local_rows[f] = rows
            rkey = ("rows", f, nmax_i)
            if rkey not in cache and held + rows.nbytes <= cache_bytes:
                cache[rkey] = rows
                held += rows.nbytes
        # Cache admission follows key order and the byte bound. Workers copy only
        # the admitted entries, so the large array copies share the same team as
        # the warm slot copies and the cold table calculations.
        keep = set(missing[:max(0, (cache_bytes - held) // table_bytes)]) if need_classes else set()

    def fill(job):
        cold, chunk = job
        if not cold:
            width = nmax_i + 1
            for key in chunk:
                depth, classes = cache[source[key]]
                place(key, depth[:width, :width], classes[:width, :width] if need_classes else None)
            return ()
        rows = {k[0]: local_rows[k[0]] for k in chunk}
        if not need_classes:
            for key, depth in zip(chunk, _depth_table_chunk((chunk, rows)), strict=True):
                place(key, depth, None)
            return ()
        additions = []
        for key, (depth, classes) in zip(chunk, _table_chunk((chunk, rows)), strict=True):
            place(key, depth, classes)
            if key in keep:
                additions.append((key, (depth.copy(), classes.copy())))
        return additions

    threads = live_threads()
    work = []
    for cold, row in ((True, missing), (False, cached)):
        width = min(TABLE_CHUNK, max(1, len(row) // threads))
        work.extend((cold, row[i:i + width]) for i in range(0, len(row), width))
    # Some callers supply the lazy built-in map. Collect results before mutating
    # the shared cache so every map route has the same read-only worker inputs.
    results = list(map_work(fill, work))
    with lock:
        # Another thread may have admitted tables since ``keep`` was chosen: admit in key order while the bound holds
        # (alone, every kept table fits, as before).
        held = _held_bytes(cache)
        for additions in results:
            for key, pair in additions:
                if key not in cache and held + table_bytes <= cache_bytes:
                    cache[key] = pair
                    held += table_bytes
    return big_depth, big_classes, depth_by_bin, classes_by_bin


def survival_bins(gaps: np.ndarray, survival: ReadSurvival, parameters: ReadStateParameters) -> np.ndarray:
    """int64[L]: each gap's survival bin, the log grid of 1 - phi on which build_tables shares tables (entry 0
    belongs to no gap)."""
    phi = survival.survival(gaps)
    log_turnover = np.log(np.clip(1.0 - phi, parameters.survival_floor, 1.0))
    return np.rint(log_turnover / np.log(parameters.survival_step)).astype(np.int64)


def build_tables(gaps: np.ndarray, survival: ReadSurvival, covering: np.ndarray, nmax: int, minor: int,
                 parameters: ReadStateParameters, *, cache: dict | None = None, cache_bytes: int = 0,
                 map_work: Callable = map, cache_lock: AbstractContextManager | None = None,
                 max_table_bytes: int | None = None) -> ReadTables:
    """Tables for the batch: gaps (bp) between consecutive sites (entry 0 ignored), per-sample covering depth per
    homologue ``covering`` [S]. Each (survival bin, depth value) pair's tables are a function of (f, mu, nmax, minor)
    alone, and their survivor laws of (f, nmax): ``cache`` (a dict the caller owns, e.g. across a contig's sample
    batches) keeps both by those keys (counted together by ``_held_bytes`` against ``cache_bytes``), and the missing
    ones are computed through ``map_work`` in chunks of TABLE_CHUNK keys. When the full stacked depth/class batch
    would exceed ``max_table_bytes`` (default ``READ_TABLE_CACHE_BYTES``, or ``min(READ_TABLE_CACHE_BYTES, cache_bytes)``
    when ``cache_bytes > 0``) across multiple depth bins, ``build_tables`` defers materialisation so ``_fit_offsets``
    streams depth-bin chunks within budget instead of allocating a single unbounded ``big_classes`` tensor."""
    b_lo, b_hi, b_w = _survival_bracket(gaps, survival, parameters)
    d_lo, d_hi, d_w = _depth_bracket(covering, parameters)
    depth_values = np.unique(np.concatenate((d_lo, d_hi)))
    depth_index = np.searchsorted(depth_values, d_lo)
    depth_index_hi = np.searchsorted(depth_values, d_hi)
    effective = np.maximum(depth_values * parameters.depth_step, parameters.minimum_arrival_depth)
    order = sorted(set(b_lo[1:].tolist()).union(set(b_hi[1:].tolist())))
    cache = {} if cache is None else cache
    lock = nullcontext() if cache_lock is None else cache_lock
    deep = deep_depth(minor, parameters.deep_tail)
    budget = READ_TABLE_CACHE_BYTES if max_table_bytes is None else max(0, int(max_table_bytes))
    if max_table_bytes is None and cache_bytes > 0:
        budget = min(budget, int(cache_bytes))
    total_bytes = table_batch_bytes(len(depth_values), len(order), nmax, minor)
    order_arr = np.array(order, dtype=np.int64)
    if len(order) > 0 and (len(depth_values) > 1 or len(order) > 1) and total_bytes > budget:
        per_depth = table_batch_bytes(1, len(order), nmax, minor)
        if per_depth > budget and len(order) > 1:
            batch_d = 1
            depth_only_bytes = len(order) * (int(nmax) + 1) ** 2 * 8
            per_bin_bytes = table_batch_bytes(1, 1, nmax, minor)
            batch_b = max(1, (budget - depth_only_bytes) // max(1, per_bin_bytes))

            def build_slice(
                d0: int,
                d1: int,
                local_depth_index: np.ndarray,
                local_depth_hi: np.ndarray | None = None,
                local_depth_w: np.ndarray | None = None,
            ) -> ReadTables:
                d_end = min(len(depth_values), max(d1, int(local_depth_hi.max()) + d0 + 1) if (local_depth_hi is not None and len(local_depth_hi)) else d1)
                bd, _, dmap, _ = _materialize_tables(
                    depth_values[d0:d_end], order, nmax, minor, parameters, cache, cache_bytes, map_work, lock,
                    need_classes=False,
                )

                def build_class_slice(b0: int, b1: int) -> np.ndarray:
                    b_end = min(len(order), b1 + 1)
                    _, bc, _, _ = _materialize_tables(
                        depth_values[d0:d_end], order[b0:b_end], nmax, minor, parameters, cache, cache_bytes, map_work, lock,
                    )
                    return bc

                return ReadTables(
                    b_lo, local_depth_index, nmax, minor, dmap, {}, int(parameters.offsets),
                    deep, float(parameters.maximum_loss), effective[d0:d_end], (order_arr, bd, None),
                    _class_stream=(len(order), batch_b, build_class_slice),
                    survival_bin_hi=b_hi, survival_weight_hi=b_w,
                    depth_bin_hi=local_depth_hi, depth_weight_hi=local_depth_w,
                )
        else:
            batch_d = max(1, budget // max(1, per_depth))

            def build_slice(
                d0: int,
                d1: int,
                local_depth_index: np.ndarray,
                local_depth_hi: np.ndarray | None = None,
                local_depth_w: np.ndarray | None = None,
            ) -> ReadTables:
                d_end = min(len(depth_values), max(d1, int(local_depth_hi.max()) + d0 + 1) if (local_depth_hi is not None and len(local_depth_hi)) else d1)
                bd, bc, dmap, cmap = _materialize_tables(
                    depth_values[d0:d_end], order, nmax, minor, parameters, cache, cache_bytes, map_work, lock
                )
                return ReadTables(
                    b_lo, local_depth_index, nmax, minor, dmap, cmap, int(parameters.offsets),
                    deep, float(parameters.maximum_loss), effective[d0:d_end], (order_arr, bd, bc),
                    survival_bin_hi=b_hi, survival_weight_hi=b_w,
                    depth_bin_hi=local_depth_hi, depth_weight_hi=local_depth_w,
                )

        depth_lazy = _LazyBinMap(
            order, lambda b: _materialize_tables(depth_values, [b], nmax, minor, parameters, cache, cache_bytes, map_work, lock, need_classes=False)[0][:, 0]
        )
        classes_lazy = _LazyBinMap(
            order, lambda b: _materialize_tables(depth_values, [b], nmax, minor, parameters, cache, cache_bytes, map_work, lock)[1][:, 0]
        )
        return ReadTables(
            b_lo, depth_index, nmax, minor, depth_lazy, classes_lazy, int(parameters.offsets),
            deep, float(parameters.maximum_loss), effective, None, (len(depth_values), batch_d, build_slice),
            survival_bin_hi=b_hi, survival_weight_hi=b_w, depth_bin_hi=depth_index_hi, depth_weight_hi=d_w,
        )
    big_depth, big_classes, depth_by_bin, classes_by_bin = _materialize_tables(
        depth_values, order, nmax, minor, parameters, cache, cache_bytes, map_work, lock
    )
    return ReadTables(
        b_lo, depth_index, nmax, minor, depth_by_bin, classes_by_bin, int(parameters.offsets),
        deep, float(parameters.maximum_loss), effective, (order_arr, big_depth, big_classes),
        survival_bin_hi=b_hi, survival_weight_hi=b_w, depth_bin_hi=depth_index_hi, depth_weight_hi=d_w,
    )


def _offset_inputs(depth: np.ndarray, loss: float, tables: ReadTables):
    """(covering depths int64[S, L, O] clamped to the tables, called-depth weights [S, L, O] rescaled per site, start
    law [S, O]) of the offset chain. Log space, rescaled per site by its largest offset weight: a called depth far
    above the tables (a spike of thousands of reads) would otherwise underflow every offset's PMF and zero the
    sample's whole chain; the per-site constant cancels in the normalised forward-backward. A site's weights are a
    function of its called depth alone. Keep the dense lookup when short, otherwise radix-group
    only the observed depths to avoid allocating a table up to a single extreme observation."""
    loss = float(min(max(loss, 0.0), tables.maximum_loss))      # a probability (ReadSurvival.loss is already clipped)
    offsets = np.arange(tables.offsets)
    depth = np.ascontiguousarray(depth, dtype=np.int64)
    peak = int(depth.max()) if depth.size else 0
    if peak <= max(tables.nmax, depth.size // tables.offsets):
        values = np.arange(peak + 1)
        codes = depth
    else:
        order = radix_order(depth.ravel().view(np.uint64))
        sorted_depth = depth.ravel()[order]
        starts = np.r_[True, sorted_depth[1:] != sorted_depth[:-1]]
        values = sorted_depth[starts]
        codes = np.empty_like(depth)
        codes.ravel()[order] = np.cumsum(starts) - 1
    log_table = binom.logpmf(offsets[None, :], values[:, None] + offsets[None, :], loss)              # [D + 1, O]
    called_table = np.exp(log_table - log_table.max(axis=1, keepdims=True))
    covering_depth = np.empty(depth.shape + (tables.offsets,), dtype=np.int64)
    called = np.empty(depth.shape + (tables.offsets,))
    with bounded_team(depth.shape[0] * _site_blocks(depth.shape[1])):
        _offset_gather(
            depth, codes, np.ascontiguousarray(called_table), int(tables.nmax - tables.offsets), covering_depth, called
        )
    cov_lo = tables.effective_covering[tables.depth_bin]
    lp_lo = poisson.logpmf(covering_depth[:, 0], 2.0 * cov_lo[:, None])
    if tables.depth_bin_hi is not None and tables.depth_weight_hi is not None:
        cov_hi = tables.effective_covering[tables.depth_bin_hi]
        dw = np.clip(np.asarray(tables.depth_weight_hi, dtype=np.float64), 0.0, 1.0)
        lp_hi = poisson.logpmf(covering_depth[:, 0], 2.0 * cov_hi[:, None])
        w_lo = 1.0 - dw[:, None]
        w_hi = dw[:, None]
        lp = np.where(
            w_hi <= 0.0,
            lp_lo,
            np.where(
                w_lo <= 0.0,
                lp_hi,
                np.logaddexp(
                    np.log(np.where(w_lo > 0.0, w_lo, 1.0)) + lp_lo,
                    np.log(np.where(w_hi > 0.0, w_hi, 1.0)) + lp_hi,
                ),
            ),
        )
    else:
        lp = lp_lo
    log_start = lp + log_table[codes[:, 0]]
    start = np.exp(log_start - log_start.max(axis=1, keepdims=True))     # log space: no underflow at high depth
    return covering_depth, called, start / start.sum(axis=1, keepdims=True)


# Linear-domain sum floor below which the offset forward-backward falls back to log-space / safe floor
# (avoids subnormal precision loss and exact underflow on extreme short-gap depth jumps while remaining
# bit-identical on normal transitions).
_OFFSET_UNDERFLOW_GUARD = 1e-250


def site_laws(posterior: np.ndarray, covering_depth: np.ndarray, tables: ReadTables) -> np.ndarray:
    """[L, S, C] class law P(class | N) at every site averaged over its offset posterior (the law the GL-anchored read
    factor is normalised against)."""
    cls, n_classes = split_class_map(tables.nmax, tables.minor)
    _, law = split_weights(tables.nmax, cls, n_classes)
    return np.einsum("lso,slox->lsx", posterior, law[covering_depth])


# Independent site intervals reuse one scratch space per work item. Grain affects scheduling only.
SITE_BLOCK = 128


def _site_blocks(n_sites):
    return (n_sites + SITE_BLOCK - 1) // SITE_BLOCK


# Exact argument types of the kernels' call sites (core.kernels audit).
_OVERLOADS = overload_table(
    {
        "_log_choose": "i64*2",
        "_log_split_likelihood": "i64*3, f64*4",
        # the sample index is a prange index: int64 in one calling kernel, uint64 in the other
        "_deep_site": "f64[4], i64|u64, i64*3, uni(f64, 2)*2, i64, f64[3], f64[2], i64",
        "_class_tables_kernel": "f64[3], i64[2], f64[2]*2, f64[5]",
        "_arrival_kernel": "f64[3], i64[1], f64[2], f64[3]",
        "_offset_messages": "f64[2], f64[3], i64[3], i64[1]*4, f64[1]*2, f64[4], i64[2], f64[3]*2",
        "_normalise_offset_product": "f64[1]*3, i64, f64[1]*2",
        "_offset_edges": "f64[3], i64[3], i64[1]*4, f64[1]*2, f64[4], i64[2], f64[3]*3, f64[4], f64[6], f64[2], f64[4]",
        "_observed_edges": "i64[3], i64[1]*4, f64[1]*2, f64[6], f64[4]",
        "_offset_operators_chunk": "f64[3], i64[3], i64[1]*4, f64[1]*2, f64[4], i64[2], f64[3]*3, i64[1], i64, f64[6], f64[2], f64[4]",
        "_site_laws_kernel": "f64[3], i64[3], i64[1], f64[2], f64[3]",
        "_offset_support": "f64[3], i64, f64, i64[2]",
        "_class_likelihood_slots": "i64[2]*3, i64",
        "_class_likelihood_bases": "i64[1]*2, f64[1], i64[2], f64[2], i64, f64[4]",
        "_class_likelihoods_blocks": "i64[2]*2, f64[1], f64[3], f64[2], i64[2], f64[4], i64, f64[4]",
        "_compose_kernel": "f64[4], i64[1], f64[4]",
        "_offset_gather": "i64[2]*2, f64[2], i64, i64[3], f64[3]",
        "_class_flow": "f64[2], i64[1]*2, i64*2, f64[6], i64*4, f64*2, f64[2], f64[2], f64[1]*2, f64[2]",
    }
)


@kernel(overloads=_OVERLOADS["_class_tables_kernel"], cache=True, parallel=True, nogil=True)
def _class_tables_kernel(ones, cls, within, law, out):
    """Lump each homologue transition into classes, keeping the split sums local to a table row."""
    width, n_classes = ones.shape[1], out.shape[4]
    for task in prange(len(ones) * width):
        table_index, total = task // width, task % width
        table = ones[table_index]
        flow = np.empty(n_classes)
        for next_total in range(width):
            result = out[table_index, total, next_total]
            for x in range(n_classes):
                for y in range(n_classes):
                    result[x, y] = 0.0
            for next_first in range(next_total + 1):
                next_second = next_total - next_first
                for x in range(n_classes):
                    flow[x] = 0.0
                for first in range(total + 1):
                    joint = table[first, next_first] * table[total - first, next_second]
                    flow[cls[total, first]] += within[total, first] * joint
                target = cls[next_total, next_first]
                for x in range(n_classes):
                    result[x, target] += flow[x]
            for x in range(n_classes):
                mass = 0.0
                for y in range(n_classes):
                    mass += result[x, y]
                for y in range(n_classes):
                    result[x, y] = result[x, y] / mass if mass > 0.0 else law[next_total, y]


@kernel(overloads=_OVERLOADS["_arrival_kernel"], cache=True, parallel=True, nogil=True)
def _arrival_kernel(laws, source, arrivals, out):
    """_arrival_table for every row of ``arrivals`` [A, N] at once: out[a, k, m] = sum over j <= min(k, m) of
    laws[source[a], k, j] arrivals[a, m - j], the first N terms of the convolution of covering depth k's survivor law
    (survivor_laws) with the arrival law, summed over the survivors in ascending order."""
    width = out.shape[1]
    for task in prange(out.shape[0] * width):
        a, k = task // width, task % width
        law = laws[source[a], k]
        new = arrivals[a]
        row = out[a, k]
        for m in range(width):
            total = 0.0
            for j in range(min(k, m) + 1):
                total += law[j] * new[m - j]
            row[m] = total


@kernel(overloads=_OVERLOADS["_site_laws_kernel"], cache=True, parallel=True, nogil=True)
def _site_laws_kernel(posterior, covering_depth, sites, law, out):
    n_samples = covering_depth.shape[0]
    blocks = (len(sites) + SITE_BLOCK - 1) // SITE_BLOCK
    for task in prange(n_samples * blocks):
        s, block = task // blocks, task % blocks
        for i in range(block * SITE_BLOCK, min(len(sites), (block + 1) * SITE_BLOCK)):
            l = sites[i]
            for c in range(law.shape[1]):
                total = 0.0
                for o in range(posterior.shape[2]):
                    total += posterior[l, s, o] * law[covering_depth[s, l, o], c]
                out[i, s, c] = total


def site_laws_fast(posterior, covering_depth, sites, tables):
    """Class laws at selected sites, contracting the offset posterior in offset order."""
    _, n_classes, _, law = _split_tables(tables.nmax, tables.minor)
    n_samples = covering_depth.shape[0]
    out = np.empty((len(sites), n_samples, n_classes))
    with bounded_team(n_samples * _site_blocks(len(sites))):
        _site_laws_kernel(posterior, np.ascontiguousarray(covering_depth), sites, law, out)
    return out


@kernel(overloads=_OVERLOADS["_offset_gather"], cache=True, parallel=True, nogil=True)
def _offset_gather(depth, codes, called_table, cap, covering_depth, called):
    """_offset_inputs' per-site arrays: covering_depth[s, l, o] = min(depth, cap) + o, called[s, l, o] =
    called_table[codes[s, l], o] (the row of the site's called depth; copies of the table's values)."""
    n_samples, n_sites = depth.shape
    n_offsets = called_table.shape[1]
    blocks = (n_sites + SITE_BLOCK - 1) // SITE_BLOCK
    for task in prange(n_samples * blocks):
        s, block = task // blocks, task % blocks
        for l in range(block * SITE_BLOCK, min(n_sites, (block + 1) * SITE_BLOCK)):
            n = depth[s, l]
            clamped = n if n < cap else cap
            for o in range(n_offsets):
                covering_depth[s, l, o] = clamped + o
                called[s, l, o] = called_table[codes[s, l], o]


@kernel(overloads=_OVERLOADS["_log_choose"], cache=True, nogil=True)
def _log_choose(n, k):
    return math.lgamma(n + 1.0) - math.lgamma(k + 1.0) - math.lgamma(n - k + 1.0)


@kernel(overloads=_OVERLOADS["_log_split_likelihood"], cache=True, nogil=True)
def _log_split_likelihood(n1, n2, a, lp1, lq1, lp2, lq2):
    """log P(a ALT among n1 reads of homologue 1 and n2 of homologue 2) = log sum_k Bin(k; n1, p1) Bin(a - k; n2, p2),
    computed in log space with max-shift so deep sites (n >= 2500) never underflow."""
    lo = max(0, a - n2)
    hi = min(n1, a)
    if lo > hi or n1 < 0 or n2 < 0:
        return -np.inf
    top = -np.inf
    for k in range(lo, hi + 1):
        r = a - k
        v = (
            _log_choose(n1, k)
            + (0.0 if k == 0 else k * lp1)
            + (0.0 if n1 == k else (n1 - k) * lq1)
            + _log_choose(n2, r)
            + (0.0 if r == 0 else r * lp2)
            + (0.0 if n2 == r else (n2 - r) * lq2)
        )
        if v > top:
            top = v
    if not math.isfinite(top):
        return -np.inf
    acc = 0.0
    for k in range(lo, hi + 1):
        r = a - k
        v = (
            _log_choose(n1, k)
            + (0.0 if k == 0 else k * lp1)
            + (0.0 if n1 == k else (n1 - k) * lq1)
            + _log_choose(n2, r)
            + (0.0 if r == 0 else r * lp2)
            + (0.0 if n2 == r else (n2 - r) * lq2)
        )
        if math.isfinite(v):
            acc += math.exp(v - top)
    return top + math.log(acc)


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _log_split_rel_binom(n, cm, a, lp_maj, lq_maj, lp_min, lq_min):
    """Exact ``_log_split_likelihood(n - cm, cm, a, lp_maj, lq_maj, lp_min, lq_min) - _log_choose(n, a)``
    for small ``cm <= minor`` using <= cm falling-factorial multiplications and ZERO lgamma calls.

    Identical to the shifted split log-likelihood since ``log C(n, a)`` is common across all split classes.
    """
    n_maj = n - cm
    lo_r = 0 if a <= n_maj else a - n_maj
    hi_r = cm if cm < a else a
    if lo_r > hi_r or n_maj < 0 or cm < 0:
        return -np.inf
    # Common denominator prod_{t=0}^{cm-1} (n - t) cancels nothing here (needed vs balanced class cm-free term).
    den = 1.0
    for t in range(cm):
        den *= float(n - t)
    inv_den = 1.0 / den
    na = n - a
    top = -np.inf
    # cm is small (typically <= 3, at most minor); keep terms in tiny local stack buffer.
    terms = np.empty(cm + 1, dtype=np.float64)
    c_cm_r = 1.0
    for r in range(cm + 1):
        if r > 0:
            c_cm_r = c_cm_r * float(cm - r + 1) / float(r)
        if r < lo_r or r > hi_r:
            terms[r] = -np.inf
            continue
        k = a - r
        # C(n - cm, a - r) * C(cm, r) / C(n, a) = C(cm, r) * prod_{t<r}(a - t) * prod_{t<cm-r}(n-a-t) / prod_{t<cm}(n - t)
        num = c_cm_r
        for t in range(r):
            num *= float(a - t)
        for t in range(cm - r):
            num *= float(na - t)
        ratio = num * inv_den
        if ratio <= 0.0:
            terms[r] = -np.inf
            continue
        v = (
            math.log(ratio)
            + (0.0 if k == 0 else k * lp_maj)
            + (0.0 if n_maj == k else (n_maj - k) * lq_maj)
            + (0.0 if r == 0 else r * lp_min)
            + (0.0 if cm == r else (cm - r) * lq_min)
        )
        terms[r] = v
        if v > top:
            top = v
    if not math.isfinite(top):
        return -np.inf
    acc = 0.0
    for r in range(lo_r, hi_r + 1):
        v = terms[r]
        if math.isfinite(v):
            d = v - top
            if d > -746.0:
                acc += math.exp(d)
    return top + math.log(acc)


@kernel(overloads=_OVERLOADS["_deep_site"], cache=True, nogil=True)
def _deep_site(out, s, l, n, a, log_p, log_q, n_classes, posterior, law, nmax):
    """Class likelihoods at a deep site (n >= the deep bound): balanced = closed form Bin(a; n, (p1 + p2) / 2);
    tail classes j <= minor marginalise hypergeometric thinning of the j minor-homologue covering reads over the
    class-conditional offset posterior with zero lgamma calls (F198; exact to ~1e-15)."""
    minor = (n_classes - 3) // 2
    n_offsets = posterior.shape[2]
    # Configs 0 (0,0) and 3 (1,1): all classes share identical log_vals[0], so exp(lv - top) == 1.0 whenever finite.
    p0_v = math.exp(log_p[0])
    p1_v = math.exp(log_p[1])
    if not ((p0_v == 0.0 and a > 0) or (p0_v == 1.0 and n > a)):
        for c in range(n_classes):
            out[s, l, 0, c] += 1.0
    if not ((p1_v == 0.0 and a > 0) or (p1_v == 1.0 and n > a)):
        for c in range(n_classes):
            out[s, l, 3, c] += 1.0

    # Heterozygote configs 1 (0, 1) and 2 (1, 0): subtract common log C(n, a) from every class log-likelihood.
    pa_het = 0.5 * (p0_v + p1_v)
    lpa_het = -np.inf if pa_het == 0.0 else math.log(pa_het)
    lqa_het = -np.inf if pa_het == 1.0 else math.log(1.0 - pa_het)
    bal_rel = (0.0 if a == 0 else a * lpa_het) + (0.0 if n == a else (n - a) * lqa_het)

    split_m2 = np.empty(minor + 1, dtype=np.float64)
    split_m1 = np.empty(minor + 1, dtype=np.float64)
    lp0, lq0 = log_p[0], log_q[0]
    lp1, lq1 = log_p[1], log_q[1]
    for cm in range(minor + 1):
        # For config (0, 1): m2 has minor cm on homologue 2 (allele 1), m1 has minor cm on homologue 1 (allele 0).
        split_m2[cm] = _log_split_rel_binom(n, cm, a, lp0, lq0, lp1, lq1)
        split_m1[cm] = _log_split_rel_binom(n, cm, a, lp1, lq1, lp0, lq0)

    has_loss = False
    for o in range(1, n_offsets):
        if posterior[l, s, o] > 0.0:
            has_loss = True
            break

    log_vals_01 = np.empty(n_classes, dtype=np.float64)
    log_vals_10 = np.empty(n_classes, dtype=np.float64)
    log_vals_01[0] = bal_rel
    log_vals_10[0] = bal_rel

    if not has_loss:
        for j in range(minor + 1):
            log_vals_01[1 + j] = split_m2[j]
            log_vals_01[minor + 2 + j] = split_m1[j]
            log_vals_10[1 + j] = split_m1[j]
            log_vals_10[minor + 2 + j] = split_m2[j]
    else:
        # Precompute class-conditional offset weights w_off[o, 1 + j] (equal to w_off[o, minor + 2 + j] by symmetry,
        # computed directly for each class to preserve exact generality) and pooled hypergeometric thinning P[j, cm].
        w_off = np.empty((n_offsets, n_classes), dtype=np.float64)
        for o in range(n_offsets):
            tot_cov = n + o
            if tot_cov > nmax:
                tot_cov = nmax
            p_o = posterior[l, s, o]
            for c in range(1, n_classes):
                w_off[o, c] = p_o * law[tot_cov, c]
        for c in range(1, n_classes):
            tot_w = 0.0
            for o in range(n_offsets):
                tot_w += w_off[o, c]
            if tot_w > 0.0:
                inv_w = 1.0 / tot_w
                for o in range(n_offsets):
                    w_off[o, c] *= inv_w
            else:
                w_off[0, c] = 1.0
                for o in range(1, n_offsets):
                    w_off[o, c] = 0.0

        # Pool thinning probabilities over offsets o BEFORE combining with split_m2/split_m1 (zero lgamma!).
        # hg(j, cm; n + o, n) = C(j, cm) * prod_{t<cm}(n - t) * prod_{t<j-cm}(o - t) / prod_{t<j}(n + o - t).
        p_thin2 = np.empty(minor + 1, dtype=np.float64)
        p_thin1 = np.empty(minor + 1, dtype=np.float64)
        for j in range(minor + 1):
            c_m2 = 1 + j
            c_m1 = minor + 2 + j
            for cm in range(j + 1):
                p_thin2[cm] = 0.0
                p_thin1[cm] = 0.0
            for o in range(n_offsets):
                w2 = w_off[o, c_m2]
                w1 = w_off[o, c_m1]
                if w2 <= 0.0 and w1 <= 0.0:
                    continue
                if j == 0:
                    p_thin2[0] += w2
                    p_thin1[0] += w1
                    continue
                den = 1.0
                for t in range(j):
                    den *= float(n + o - t)
                inv_den = 1.0 / den
                cm_lo = 0 if j <= o else j - o
                c_j_cm = 1.0
                for cm in range(j + 1):
                    if cm > 0:
                        c_j_cm = c_j_cm * float(j - cm + 1) / float(cm)
                    if cm < cm_lo:
                        continue
                    num = c_j_cm
                    for t in range(cm):
                        num *= float(n - t)
                    for t in range(j - cm):
                        num *= float(o - t)
                    hg = num * inv_den
                    p_thin2[cm] += w2 * hg
                    p_thin1[cm] += w1 * hg

            # Combine pooled thinning weights with split_m2/split_m1 for both (0, 1) and (1, 0).
            top_01_m2 = -np.inf
            top_01_m1 = -np.inf
            top_10_m2 = -np.inf
            top_10_m1 = -np.inf
            for cm in range(j + 1):
                pt2 = p_thin2[cm]
                pt1 = p_thin1[cm]
                if pt2 > 0.0:
                    lpt2 = math.log(pt2)
                    if math.isfinite(split_m2[cm]):
                        v = lpt2 + split_m2[cm]
                        if v > top_01_m2:
                            top_01_m2 = v
                    if math.isfinite(split_m1[cm]):
                        v = lpt2 + split_m1[cm]
                        if v > top_10_m2:
                            top_10_m2 = v
                if pt1 > 0.0:
                    lpt1 = math.log(pt1)
                    if math.isfinite(split_m1[cm]):
                        v = lpt1 + split_m1[cm]
                        if v > top_01_m1:
                            top_01_m1 = v
                    if math.isfinite(split_m2[cm]):
                        v = lpt1 + split_m2[cm]
                        if v > top_10_m1:
                            top_10_m1 = v
            if math.isfinite(top_01_m2):
                acc = 0.0
                for cm in range(j + 1):
                    if p_thin2[cm] > 0.0 and math.isfinite(split_m2[cm]):
                        d = math.log(p_thin2[cm]) + split_m2[cm] - top_01_m2
                        if d > -746.0:
                            acc += math.exp(d)
                log_vals_01[c_m2] = top_01_m2 + math.log(acc)
            else:
                log_vals_01[c_m2] = -np.inf
            if math.isfinite(top_01_m1):
                acc = 0.0
                for cm in range(j + 1):
                    if p_thin1[cm] > 0.0 and math.isfinite(split_m1[cm]):
                        d = math.log(p_thin1[cm]) + split_m1[cm] - top_01_m1
                        if d > -746.0:
                            acc += math.exp(d)
                log_vals_01[c_m1] = top_01_m1 + math.log(acc)
            else:
                log_vals_01[c_m1] = -np.inf
            if math.isfinite(top_10_m2):
                acc = 0.0
                for cm in range(j + 1):
                    if p_thin2[cm] > 0.0 and math.isfinite(split_m1[cm]):
                        d = math.log(p_thin2[cm]) + split_m1[cm] - top_10_m2
                        if d > -746.0:
                            acc += math.exp(d)
                log_vals_10[c_m2] = top_10_m2 + math.log(acc)
            else:
                log_vals_10[c_m2] = -np.inf
            if math.isfinite(top_10_m1):
                acc = 0.0
                for cm in range(j + 1):
                    if p_thin1[cm] > 0.0 and math.isfinite(split_m2[cm]):
                        d = math.log(p_thin1[cm]) + split_m2[cm] - top_10_m1
                        if d > -746.0:
                            acc += math.exp(d)
                log_vals_10[c_m1] = top_10_m1 + math.log(acc)
            else:
                log_vals_10[c_m1] = -np.inf

    top01 = log_vals_01[0]
    top10 = log_vals_10[0]
    for c in range(1, n_classes):
        if log_vals_01[c] > top01:
            top01 = log_vals_01[c]
        if log_vals_10[c] > top10:
            top10 = log_vals_10[c]
    if math.isfinite(top01):
        for c in range(n_classes):
            lv = log_vals_01[c]
            if math.isfinite(lv):
                d = lv - top01
                out[s, l, 1, c] += 0.0 if d < -746.0 else math.exp(d)
    if math.isfinite(top10):
        for c in range(n_classes):
            lv = log_vals_10[c]
            if math.isfinite(lv):
                d = lv - top10
                out[s, l, 2, c] += 0.0 if d < -746.0 else math.exp(d)


def _stacked_tables(tables: ReadTables, depth: bool = True, classes: bool = True):
    """(table index per site int64[L] (entry 0 unused), depth tables [D, B, N, N'], class tables [D, B, N, N', C, C]):
    the per-survival-bin tables as arrays for the kernels; only the requested ones are stacked (None otherwise: the
    class tables of a batch with many survival bins and depth values are gigabytes)."""
    if tables._stream is not None or (classes and tables._class_stream is not None):
        raise ValueError("cannot stack a streamed ReadTables; iterate tables._stream depth slices instead")
    keys = tables.stacked[0] if tables.stacked is not None else np.array(sorted(tables.depth), dtype=np.int64)
    index = np.clip(np.searchsorted(keys, tables.survival_bin), 0, max(len(keys) - 1, 0)).astype(np.int64)
    index[0] = 0
    if tables.stacked is not None:
        _, big_depth, big_classes = tables.stacked
        return index, big_depth if depth else None, big_classes if classes else None
    return (index, np.ascontiguousarray(np.stack([tables.depth[k] for k in keys], axis=1)) if depth else None,
            np.ascontiguousarray(np.stack([tables.classes[k] for k in keys], axis=1)) if classes else None)


def _interp_indices(tables: ReadTables, sindex: np.ndarray, dbin: np.ndarray):
    """Return contiguous (sindex_hi, sweight, dbin_hi, dweight) for bilinear transition interpolation (D03-16)."""
    keys = tables.stacked[0] if tables.stacked is not None else np.array(sorted(tables.depth), dtype=np.int64)
    if tables.survival_bin_hi is not None and tables.survival_weight_hi is not None:
        sindex_hi = np.clip(np.searchsorted(keys, tables.survival_bin_hi), 0, max(len(keys) - 1, 0)).astype(np.int64)
        sindex_hi[0] = 0
        sweight = np.ascontiguousarray(tables.survival_weight_hi, dtype=np.float64)
        sweight[0] = 0.0
    else:
        sindex_hi = sindex
        sweight = np.zeros(len(sindex), dtype=np.float64)
    if tables.depth_bin_hi is not None and tables.depth_weight_hi is not None:
        dbin_hi = np.ascontiguousarray(tables.depth_bin_hi, dtype=np.int64)
        dweight = np.ascontiguousarray(tables.depth_weight_hi, dtype=np.float64)
    else:
        dbin_hi = dbin
        dweight = np.zeros(len(dbin), dtype=np.float64)
    return np.ascontiguousarray(sindex_hi, dtype=np.int64), sweight, dbin_hi, dweight


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _interp_dtab(dtab, d0, d1, wd, b0, b1, ws, n0, n1):
    """Bilinear interpolation of depth transition probability across bracketing (depth, survival) bins."""
    if wd == 0.0 and ws == 0.0:
        return dtab[d0, b0, n0, n1]
    v0 = dtab[d0, b0, n0, n1] if ws == 0.0 else (1.0 - ws) * dtab[d0, b0, n0, n1] + ws * dtab[d0, b1, n0, n1]
    if wd == 0.0:
        return v0
    v1 = dtab[d1, b0, n0, n1] if ws == 0.0 else (1.0 - ws) * dtab[d1, b0, n0, n1] + ws * dtab[d1, b1, n0, n1]
    return (1.0 - wd) * v0 + wd * v1


@kernel(overloads=_OVERLOADS["_observed_edges"], cache=True, parallel=True, nogil=True)
def _observed_edges(counts, bins, bins_hi, slots, slots_hi, sweight, dweight, classes, operators):
    """Gather the bilinearly interpolated depth-conditioned class matrix for each edge when loss == 0 (D03-16)."""
    samples, sites, _ = counts.shape
    width = classes.shape[-1]
    blocks = (sites + SITE_BLOCK - 1) // SITE_BLOCK
    for task in prange(samples * blocks):
        sample, block = task // blocks, task % blocks
        d0 = slots[sample]
        d1 = slots_hi[sample]
        wd = dweight[sample]
        if block == 0:
            for x in range(width):
                for y in range(width):
                    operators[0, sample, x, y] = 1.0 if x == y else 0.0
        for site in range(max(1, block * SITE_BLOCK), min(sites, (block + 1) * SITE_BLOCK)):
            left, right = counts[sample, site - 1, 0], counts[sample, site, 0]
            b0 = bins[site]
            b1 = bins_hi[site]
            ws = sweight[site]
            if wd == 0.0 and ws == 0.0:
                for x in range(width):
                    for y in range(width):
                        operators[site, sample, x, y] = classes[d0, b0, left, right, x, y]
            elif wd == 0.0:
                c0 = 1.0 - ws
                for x in range(width):
                    for y in range(width):
                        operators[site, sample, x, y] = (
                            c0 * classes[d0, b0, left, right, x, y] + ws * classes[d0, b1, left, right, x, y]
                        )
            elif ws == 0.0:
                c0 = 1.0 - wd
                for x in range(width):
                    for y in range(width):
                        operators[site, sample, x, y] = (
                            c0 * classes[d0, b0, left, right, x, y] + wd * classes[d1, b0, left, right, x, y]
                        )
            else:
                w00 = (1.0 - wd) * (1.0 - ws)
                w01 = (1.0 - wd) * ws
                w10 = wd * (1.0 - ws)
                w11 = wd * ws
                for x in range(width):
                    for y in range(width):
                        operators[site, sample, x, y] = (
                            w00 * classes[d0, b0, left, right, x, y]
                            + w01 * classes[d0, b1, left, right, x, y]
                            + w10 * classes[d1, b0, left, right, x, y]
                            + w11 * classes[d1, b1, left, right, x, y]
                        )


def _fill_resident_corners(resident, depths, b0, b1, sw, d0, d1, dw, support):
    """Materialise only the active bracketing corners of resident DepthSlots."""
    resident.fill(depths, b0, d0, support)
    has_s = bool(np.any(sw > 0.0))
    has_d = bool(np.any(dw > 0.0))
    if has_s:
        resident.fill(depths, b1, d0, support)
    if has_d:
        resident.fill(depths, b0, d1, support)
    if has_s and has_d:
        resident.fill(depths, b1, d1, support)


def observed_depth_operators(depth: np.ndarray, tables: ReadTables):
    """Zero-loss painting with resident or streamed tables, retaining just the supported offset."""
    samples, sites = depth.shape
    if tables._stream is not None:
        n_depths, batch_d, build_slice = tables._stream
        _, n_classes, _, _ = _split_tables(tables.nmax, tables.minor)
        operators = np.empty((sites, samples, n_classes, n_classes), dtype=np.float64)
        counts = np.ascontiguousarray(np.minimum(depth, tables.nmax - tables.offsets), dtype=np.int64).reshape(
            samples, sites, 1
        )
        dbin = np.asarray(tables.depth_bin, dtype=np.int64)
        order_s = np.argsort(dbin, kind="stable")
        offsets_d = np.searchsorted(dbin[order_s], np.arange(0, n_depths + 1, dtype=np.int64))
        for d0 in range(0, n_depths, batch_d):
            d1 = min(d0 + batch_d, n_depths)
            lo, hi = int(offsets_d[d0]), int(offsets_d[d1])
            if hi <= lo:
                continue
            sel = order_s[lo:hi]
            if batch_d > 1 and hi - lo > 1:
                sel = np.sort(sel)
            local_lo = np.ascontiguousarray(dbin[sel] - d0, dtype=np.int64)
            local_hi = (
                np.ascontiguousarray(tables.depth_bin_hi[sel] - d0, dtype=np.int64)
                if tables.depth_bin_hi is not None
                else None
            )
            local_w = (
                np.ascontiguousarray(tables.depth_weight_hi[sel], dtype=np.float64)
                if tables.depth_weight_hi is not None
                else None
            )
            sub_tables = build_slice(d0, d1, local_lo, local_hi, local_w)
            _, sub_ops, _ = observed_depth_operators(depth[sel], sub_tables)
            operators[:, sel] = sub_ops
            del sub_ops, sub_tables
        return np.ones((sites, samples, 1)), operators, counts
    if tables._class_stream is not None:
        # Lazy bin-streamed zero-loss path (width = 1): mark and fill only observed (n0, n1) per bin chunk.
        counts = np.ascontiguousarray(np.minimum(depth, tables.nmax - tables.offsets), dtype=np.int64).reshape(
            samples, sites, 1
        )
        bins, _, _ = _stacked_tables(tables, classes=False)
        dbin = np.ascontiguousarray(tables.depth_bin, dtype=np.int64)
        bins_hi, sweight, dbin_hi, dweight = _interp_indices(tables, bins, dbin)
        _, width, _, _ = _split_tables(tables.nmax, tables.minor)
        operators = np.empty((sites, samples, width, width), dtype=np.float64)
        if sites > 0:
            operators[0] = np.eye(width, dtype=np.float64)
        n_bins, batch_b, build_class_slice = tables._class_stream
        edge_bins = bins[1:]
        site_order = np.argsort(edge_bins, kind="stable") + 1
        b_offsets = np.searchsorted(edge_bins[site_order - 1], np.arange(0, n_bins + 1, dtype=np.int64))
        empty_sup = np.empty((0, 0), dtype=np.int64)
        for b0 in range(0, n_bins, batch_b):
            b1 = min(b0 + batch_b, n_bins)
            lo, hi = int(b_offsets[b0]), int(b_offsets[b1])
            if hi <= lo:
                continue
            sites_chunk = np.ascontiguousarray(site_order[lo:hi], dtype=np.int64)
            try:
                ctab_chunk = build_class_slice(
                    b0, b1, sites_chunk, counts, bins, bins_hi, sweight, dbin, dbin_hi, dweight, empty_sup
                )
            except TypeError:
                ctab_chunk = build_class_slice(b0, b1)
            for l in sites_chunk:
                lb0 = int(bins[l]) - int(b0)
                lb1 = int(bins_hi[l]) - int(b0)
                ws = float(sweight[l])
                for s in range(samples):
                    d0_s, d1_s, wd = int(dbin[s]), int(dbin_hi[s]), float(dweight[s])
                    left, right = int(counts[s, l - 1, 0]), int(counts[s, l, 0])
                    if wd == 0.0 and ws == 0.0:
                        operators[l, s] = ctab_chunk[d0_s, lb0, left, right]
                    elif wd == 0.0:
                        operators[l, s] = (1.0 - ws) * ctab_chunk[d0_s, lb0, left, right] + ws * ctab_chunk[d0_s, lb1, left, right]
                    elif ws == 0.0:
                        operators[l, s] = (1.0 - wd) * ctab_chunk[d0_s, lb0, left, right] + wd * ctab_chunk[d1_s, lb0, left, right]
                    else:
                        operators[l, s] = (
                            (1.0 - wd) * (1.0 - ws) * ctab_chunk[d0_s, lb0, left, right]
                            + (1.0 - wd) * ws * ctab_chunk[d0_s, lb1, left, right]
                            + wd * (1.0 - ws) * ctab_chunk[d1_s, lb0, left, right]
                            + wd * ws * ctab_chunk[d1_s, lb1, left, right]
                        )
            del ctab_chunk
        return np.ones((sites, samples, 1)), operators, counts
    counts = np.ascontiguousarray(np.minimum(depth, tables.nmax - tables.offsets), dtype=np.int64)
    counts = counts.reshape(samples, sites, 1)
    bins, _, classes = _stacked_tables(tables)
    dbin = np.ascontiguousarray(tables.depth_bin, dtype=np.int64)
    bins_hi, sweight, dbin_hi, dweight = _interp_indices(tables, bins, dbin)
    if tables._resident is not None:
        empty_sup = np.empty((0, 0), dtype=np.int64)
        _fill_resident_corners(tables._resident, counts, bins, bins_hi, sweight, dbin, dbin_hi, dweight, empty_sup)
    width = classes.shape[-1]
    operators = np.empty((sites, samples, width, width))
    with bounded_team(samples * _site_blocks(sites)):
        _observed_edges(counts, bins, bins_hi, dbin, dbin_hi, sweight, dweight, classes, operators)
    return np.ones((sites, samples, 1)), operators, counts


@kernel(overloads=_OVERLOADS["_class_flow"], cache=True, nogil=True)
def _class_flow(joint, left, right, previous, current, ctab, d0, d1, b0, b1, wd, ws, law, flow, marg, targ, out):
    """Mix the bilinearly interpolated class transition over one edge's joint depth law, in offset order.

    Exploits exact homologue symmetry (computing only rows 0..half and mirroring), certified marginal-scaled
    negligible-entry pruning (< 1e-14 per-row contribution), hoisted interpolation dispatch, and lazy target fallback.
    """
    n_classes = law.shape[1]
    half = (n_classes - 1) >> 1
    for x in range(half + 1):
        marg[x] = 0.0
        for y in range(n_classes):
            flow[x, y] = 0.0
    # Compute source-class marginals first to obtain exact per-offset pruning thresholds (zero loss of minor-class accuracy).
    for o in range(previous):
        p_o = 0.0
        for q in range(current):
            p_o += joint[o, q]
        if p_o == 0.0:
            continue
        n0 = left[o]
        for x in range(half + 1):
            marg[x] += p_o * law[n0, x]

    # Hoist bilinear interpolation mode outside the (o, q) loop (zero per-entry branches or 6D indexing).
    if wd == 0.0 and ws == 0.0:
        c00 = ctab[d0, b0]
        for o in range(previous):
            n0 = left[o]
            # Per-offset skip threshold: skipping p <= cut changes every row x by at most 1e-14.
            max_rel = 0.0
            for x in range(half + 1):
                mx = marg[x]
                if mx > 0.0:
                    r = law[n0, x] / mx
                    if r > max_rel:
                        max_rel = r
            if max_rel == 0.0:
                continue
            cut = 1e-15 / max_rel
            for q in range(current):
                p = joint[o, q]
                if p <= cut:
                    continue
                n1 = right[q]
                w0 = p * law[n0, 0]
                if w0 > 0.0:
                    for y in range(half + 1):
                        flow[0, y] += w0 * c00[n0, n1, 0, y]
                for x in range(1, half + 1):
                    wx = p * law[n0, x]
                    if wx == 0.0:
                        continue
                    for y in range(n_classes):
                        flow[x, y] += wx * c00[n0, n1, x, y]
    elif wd == 0.0:
        w00 = 1.0 - ws
        c00 = ctab[d0, b0]
        c01 = ctab[d0, b1]
        for o in range(previous):
            n0 = left[o]
            max_rel = 0.0
            for x in range(half + 1):
                mx = marg[x]
                if mx > 0.0:
                    r = law[n0, x] / mx
                    if r > max_rel:
                        max_rel = r
            if max_rel == 0.0:
                continue
            cut = 1e-15 / max_rel
            for q in range(current):
                p = joint[o, q]
                if p <= cut:
                    continue
                n1 = right[q]
                w0 = p * law[n0, 0]
                if w0 > 0.0:
                    a0 = w0 * w00
                    a1 = w0 * ws
                    for y in range(half + 1):
                        flow[0, y] += a0 * c00[n0, n1, 0, y] + a1 * c01[n0, n1, 0, y]
                for x in range(1, half + 1):
                    wx = p * law[n0, x]
                    if wx == 0.0:
                        continue
                    a0 = wx * w00
                    a1 = wx * ws
                    for y in range(n_classes):
                        flow[x, y] += a0 * c00[n0, n1, x, y] + a1 * c01[n0, n1, x, y]
    elif ws == 0.0:
        w00 = 1.0 - wd
        c00 = ctab[d0, b0]
        c10 = ctab[d1, b0]
        for o in range(previous):
            n0 = left[o]
            max_rel = 0.0
            for x in range(half + 1):
                mx = marg[x]
                if mx > 0.0:
                    r = law[n0, x] / mx
                    if r > max_rel:
                        max_rel = r
            if max_rel == 0.0:
                continue
            cut = 1e-15 / max_rel
            for q in range(current):
                p = joint[o, q]
                if p <= cut:
                    continue
                n1 = right[q]
                w0 = p * law[n0, 0]
                if w0 > 0.0:
                    a0 = w0 * w00
                    a1 = w0 * wd
                    for y in range(half + 1):
                        flow[0, y] += a0 * c00[n0, n1, 0, y] + a1 * c10[n0, n1, 0, y]
                for x in range(1, half + 1):
                    wx = p * law[n0, x]
                    if wx == 0.0:
                        continue
                    a0 = wx * w00
                    a1 = wx * wd
                    for y in range(n_classes):
                        flow[x, y] += a0 * c00[n0, n1, x, y] + a1 * c10[n0, n1, x, y]
    else:
        w00 = (1.0 - wd) * (1.0 - ws)
        w01 = (1.0 - wd) * ws
        w10 = wd * (1.0 - ws)
        w11 = wd * ws
        c00 = ctab[d0, b0]
        c01 = ctab[d0, b1]
        c10 = ctab[d1, b0]
        c11 = ctab[d1, b1]
        for o in range(previous):
            n0 = left[o]
            max_rel = 0.0
            for x in range(half + 1):
                mx = marg[x]
                if mx > 0.0:
                    r = law[n0, x] / mx
                    if r > max_rel:
                        max_rel = r
            if max_rel == 0.0:
                continue
            cut = 1e-15 / max_rel
            for q in range(current):
                p = joint[o, q]
                if p <= cut:
                    continue
                n1 = right[q]
                w0 = p * law[n0, 0]
                if w0 > 0.0:
                    for y in range(half + 1):
                        flow[0, y] += w0 * (
                            w00 * c00[n0, n1, 0, y]
                            + w01 * c01[n0, n1, 0, y]
                            + w10 * c10[n0, n1, 0, y]
                            + w11 * c11[n0, n1, 0, y]
                        )
                for x in range(1, half + 1):
                    wx = p * law[n0, x]
                    if wx == 0.0:
                        continue
                    for y in range(n_classes):
                        flow[x, y] += wx * (
                            w00 * c00[n0, n1, x, y]
                            + w01 * c01[n0, n1, x, y]
                            + w10 * c10[n0, n1, x, y]
                            + w11 * c11[n0, n1, x, y]
                        )

    need_targ = False
    for x in range(half + 1):
        if marg[x] <= 0.0:
            need_targ = True
            break
    if need_targ:
        for y in range(n_classes):
            targ[y] = 0.0
        for q in range(current):
            p_q = 0.0
            for o in range(previous):
                p_q += joint[o, q]
            if p_q == 0.0:
                continue
            n1 = right[q]
            for y in range(n_classes):
                targ[y] += p_q * law[n1, y]
        targ_mass = 0.0
        for y in range(n_classes):
            targ_mass += targ[y]
        if targ_mass > 0.0:
            inv_tm = 1.0 / targ_mass
            for y in range(n_classes):
                targ[y] *= inv_tm
        else:
            n1_fallback = right[0]
            for y in range(n_classes):
                targ[y] = law[n1_fallback, y]

    # Row 0 (balanced source): symmetric destination halves.
    if marg[0] > 0.0:
        inv0 = 1.0 / marg[0]
        out[0, 0] = flow[0, 0] * inv0
        for y in range(1, half + 1):
            v = flow[0, y] * inv0
            out[0, y] = v
            out[0, y + half] = v
    else:
        for y in range(n_classes):
            out[0, y] = targ[y]

    # Rows 1..half mirrored into rows half+1..n_classes-1 with swapped destination halves.
    for x in range(1, half + 1):
        x_dual = x + half
        if marg[x] > 0.0:
            invx = 1.0 / marg[x]
            v0 = flow[x, 0] * invx
            out[x, 0] = v0
            out[x_dual, 0] = v0
            for y in range(1, half + 1):
                vy = flow[x, y] * invx
                vd = flow[x, y + half] * invx
                out[x, y] = vy
                out[x, y + half] = vd
                out[x_dual, y] = vd
                out[x_dual, y + half] = vy
        else:
            for y in range(n_classes):
                out[x, y] = targ[y]
                out[x_dual, y] = targ[y]


@kernel(overloads=(), cache=True, inline="always", nogil=True)
def _normalise_log_row(log_buf, top, length, out_row, offset):
    """Write softmax(log_buf[:length] - top) to ``out_row[offset:]`` and return whether its sum is positive."""
    if not math.isfinite(top):
        return False
    total = 0.0
    for q in range(length):
        v = math.exp(log_buf[q] - top) if math.isfinite(log_buf[q]) else 0.0
        out_row[offset + q] = v
        total += v
    if total <= 0.0:
        return False
    for q in range(length):
        out_row[offset + q] /= total
    return True


@kernel(overloads=_OVERLOADS["_offset_messages"], cache=True, parallel=True, nogil=True)
def _offset_messages(start, called, cdepth, sindex, sindex_hi, dbin, dbin_hi, sweight, dweight, dtab, support, fwd, bwd):
    """Two independent directions per sample with bilinearly interpolated (depth, survival) transitions (D03-16)."""
    n_samples, n_sites, n_off = fwd.shape
    full = support.shape[0] == 0
    for task in prange(2 * n_samples):
        s = task // 2
        d0 = dbin[s]
        d1 = dbin_hi[s]
        wd = dweight[s]
        log_buf = np.empty(n_off)
        if task % 2 == 0:
            previous = n_off if full else support[s, 0]
            for o in range(previous):
                fwd[s, 0, o] = start[s, o]
            if previous < start.shape[1]:
                total = fwd[s, 0, :previous].sum()
                if total > 0.0:
                    fwd[s, 0, :previous] /= total
                else:
                    for o in range(previous):
                        fwd[s, 0, o] = 1.0 / previous
            for l in range(1, n_sites):
                b0 = sindex[l]
                b1 = sindex_hi[l]
                ws = sweight[l]
                current = n_off if full else support[s, l]
                total = 0.0
                for q in range(current):
                    acc = 0.0
                    n1 = cdepth[s, l, q]
                    for o in range(previous):
                        acc += fwd[s, l - 1, o] * _interp_dtab(dtab, d0, d1, wd, b0, b1, ws, cdepth[s, l - 1, o], n1)
                    value = acc * called[s, l, q]
                    fwd[s, l, q] = value
                    total += value
                if total >= _OFFSET_UNDERFLOW_GUARD:
                    for q in range(current):
                        fwd[s, l, q] /= total
                else:
                    top = -np.inf
                    for q in range(current):
                        cq = called[s, l, q]
                        if cq <= 0.0:
                            log_buf[q] = -np.inf
                            continue
                        mt = -np.inf
                        n1 = cdepth[s, l, q]
                        for o in range(previous):
                            fp = fwd[s, l - 1, o]
                            tv = _interp_dtab(dtab, d0, d1, wd, b0, b1, ws, cdepth[s, l - 1, o], n1)
                            if fp > 0.0 and tv > 0.0:
                                lt = math.log(fp) + math.log(tv)
                                if lt > mt:
                                    mt = lt
                        if math.isfinite(mt):
                            sacc = 0.0
                            for o in range(previous):
                                fp = fwd[s, l - 1, o]
                                tv = _interp_dtab(dtab, d0, d1, wd, b0, b1, ws, cdepth[s, l - 1, o], n1)
                                if fp > 0.0 and tv > 0.0:
                                    sacc += math.exp(math.log(fp) + math.log(tv) - mt)
                            lv = mt + math.log(sacc) + math.log(cq)
                            log_buf[q] = lv
                            if lv > top:
                                top = lv
                        else:
                            log_buf[q] = -np.inf
                    if math.isfinite(top):
                        if not _normalise_log_row(log_buf, top, current, fwd[s, l], 0):
                            for q in range(current):
                                fwd[s, l, q] = 1.0 / current
                    else:
                        ctotal = 0.0
                        for q in range(current):
                            ctotal += called[s, l, q]
                        for q in range(current):
                            fwd[s, l, q] = called[s, l, q] / ctotal if ctotal > 0.0 else 1.0 / current
                previous = current
        else:
            current = n_off if full else support[s, n_sites - 1]
            bwd[s, n_sites - 1, :current] = 1.0
            for l in range(n_sites - 1, 0, -1):
                b0 = sindex[l]
                b1 = sindex_hi[l]
                ws = sweight[l]
                previous = n_off if full else support[s, l - 1]
                total = 0.0
                for o in range(previous):
                    acc = 0.0
                    n0 = cdepth[s, l - 1, o]
                    for q in range(current):
                        acc += _interp_dtab(dtab, d0, d1, wd, b0, b1, ws, n0, cdepth[s, l, q]) * called[s, l, q] * bwd[s, l, q]
                    bwd[s, l - 1, o] = acc
                    total += acc
                if total >= _OFFSET_UNDERFLOW_GUARD:
                    for o in range(previous):
                        bwd[s, l - 1, o] /= total
                else:
                    top = -np.inf
                    for o in range(previous):
                        mt = -np.inf
                        n0 = cdepth[s, l - 1, o]
                        for q in range(current):
                            tv = _interp_dtab(dtab, d0, d1, wd, b0, b1, ws, n0, cdepth[s, l, q])
                            cq = called[s, l, q]
                            bq = bwd[s, l, q]
                            if tv > 0.0 and cq > 0.0 and bq > 0.0:
                                lt = math.log(tv) + math.log(cq) + math.log(bq)
                                if lt > mt:
                                    mt = lt
                        if math.isfinite(mt):
                            sacc = 0.0
                            for q in range(current):
                                tv = _interp_dtab(dtab, d0, d1, wd, b0, b1, ws, n0, cdepth[s, l, q])
                                cq = called[s, l, q]
                                bq = bwd[s, l, q]
                                if tv > 0.0 and cq > 0.0 and bq > 0.0:
                                    sacc += math.exp(math.log(tv) + math.log(cq) + math.log(bq) - mt)
                            lv = mt + math.log(sacc)
                            log_buf[o] = lv
                            if lv > top:
                                top = lv
                        else:
                            log_buf[o] = -np.inf
                    if not _normalise_log_row(log_buf, top, previous, bwd[s, l - 1], 0):
                        for o in range(previous):
                            bwd[s, l - 1, o] = 1.0 / previous
                current = previous


@kernel(overloads=_OVERLOADS["_normalise_offset_product"], cache=True, nogil=True)
def _normalise_offset_product(fwd_row, bwd_row, called_row, length, log_vec, out_row):
    """Normalise fwd * bwd over [0, length), falling back to log-space, fwd, called, or uniform on underflow."""
    total = 0.0
    for o in range(length):
        total += fwd_row[o] * bwd_row[o]
    if total >= _OFFSET_UNDERFLOW_GUARD:
        for o in range(length):
            out_row[o] = (fwd_row[o] * bwd_row[o]) / total
        return
    top = -np.inf
    for o in range(length):
        fo = fwd_row[o]
        bo = bwd_row[o]
        if fo > 0.0 and bo > 0.0:
            lv = math.log(fo) + math.log(bo)
            log_vec[o] = lv
            if lv > top:
                top = lv
        else:
            log_vec[o] = -np.inf
    if math.isfinite(top) and _normalise_log_row(log_vec, top, length, out_row, 0):
        return
    ftotal = 0.0
    for o in range(length):
        ftotal += fwd_row[o]
    if ftotal > 0.0:
        for o in range(length):
            out_row[o] = fwd_row[o] / ftotal
        return
    ctotal = 0.0
    for o in range(length):
        ctotal += called_row[o]
    if ctotal > 0.0:
        for o in range(length):
            out_row[o] = called_row[o] / ctotal
        return
    for o in range(length):
        out_row[o] = 1.0 / length


@kernel(overloads=_OVERLOADS["_offset_edges"], cache=True, parallel=True, nogil=True)
def _offset_edges(
    called, cdepth, sindex, sindex_hi, dbin, dbin_hi, sweight, dweight, dtab, support, fwd, bwd, posterior, pairwise, ctab, law, operators
):
    """Site marginals and bilinearly interpolated edge laws from the saved directional messages (D03-16)."""
    n_samples, n_sites, n_off = fwd.shape
    full = support.shape[0] == 0
    store_pairs = pairwise.shape[0] != 0
    build_operators = operators.shape[0] != 0
    n_classes = law.shape[1]
    blocks = (n_sites + SITE_BLOCK - 1) // SITE_BLOCK
    for task in prange(n_samples * blocks):
        s, block = task // blocks, task % blocks
        d0 = dbin[s]
        d1 = dbin_hi[s]
        wd = dweight[s]
        edge_width = n_off if build_operators else 0
        edge = np.empty((edge_width, edge_width))
        log_vec = np.empty(n_off)
        p_prev = np.empty(n_off)
        flow = np.empty((n_classes, n_classes))
        marg = np.empty(n_classes)
        targ = np.empty(n_classes)
        for l in range(block * SITE_BLOCK, min(n_sites, (block + 1) * SITE_BLOCK)):
            current = n_off if full else support[s, l]
            if l == n_sites - 1:
                posterior[l, s, :current] = fwd[s, l, :current]
            else:
                _normalise_offset_product(fwd[s, l], bwd[s, l], called[s, l], current, log_vec, posterior[l, s])
            posterior[l, s, current:] = 0.0
            if l == 0:
                if build_operators:
                    for x in range(n_classes):
                        for y in range(n_classes):
                            operators[0, s, x, y] = 1.0 if x == y else 0.0
                continue
            if store_pairs or build_operators:
                b0 = sindex[l]
                b1 = sindex_hi[l]
                ws = sweight[l]
                previous = n_off if full else support[s, l - 1]
                joint = edge if build_operators else pairwise[l, s]
                total = 0.0
                for o in range(previous):
                    n0 = cdepth[s, l - 1, o]
                    for q in range(current):
                        tv = _interp_dtab(dtab, d0, d1, wd, b0, b1, ws, n0, cdepth[s, l, q])
                        value = fwd[s, l - 1, o] * tv * called[s, l, q] * bwd[s, l, q]
                        joint[o, q] = value
                        total += value
                if total >= _OFFSET_UNDERFLOW_GUARD:
                    for o in range(previous):
                        for q in range(current):
                            joint[o, q] /= total
                else:
                    top = -np.inf
                    for o in range(previous):
                        fp = fwd[s, l - 1, o]
                        if fp <= 0.0:
                            continue
                        lfp = math.log(fp)
                        n0 = cdepth[s, l - 1, o]
                        for q in range(current):
                            tv = _interp_dtab(dtab, d0, d1, wd, b0, b1, ws, n0, cdepth[s, l, q])
                            cq = called[s, l, q]
                            bq = bwd[s, l, q]
                            if tv > 0.0 and cq > 0.0 and bq > 0.0:
                                lv = lfp + math.log(tv) + math.log(cq) + math.log(bq)
                                if lv > top:
                                    top = lv
                    if math.isfinite(top):
                        total = 0.0
                        for o in range(previous):
                            fp = fwd[s, l - 1, o]
                            lfp = math.log(fp) if fp > 0.0 else -np.inf
                            n0 = cdepth[s, l - 1, o]
                            for q in range(current):
                                tv = _interp_dtab(dtab, d0, d1, wd, b0, b1, ws, n0, cdepth[s, l, q])
                                cq = called[s, l, q]
                                bq = bwd[s, l, q]
                                if fp > 0.0 and tv > 0.0 and cq > 0.0 and bq > 0.0:
                                    v = math.exp(lfp + math.log(tv) + math.log(cq) + math.log(bq) - top)
                                else:
                                    v = 0.0
                                joint[o, q] = v
                                total += v
                        for o in range(previous):
                            for q in range(current):
                                joint[o, q] /= total
                    else:
                        # All-zero transition on extreme depth jump: independent product of site marginals.
                        _normalise_offset_product(fwd[s, l - 1], bwd[s, l - 1], called[s, l - 1], previous, log_vec, p_prev)
                        for o in range(previous):
                            for q in range(current):
                                joint[o, q] = p_prev[o] * posterior[l, s, q]
                if build_operators:
                    _class_flow(joint, cdepth[s, l - 1], cdepth[s, l], previous, current, ctab,
                                d0, d1, b0, b1, wd, ws, law, flow, marg, targ, operators[l, s])


@kernel(overloads=_OVERLOADS["_offset_operators_chunk"], cache=True, parallel=True, nogil=True)
def _offset_operators_chunk(
    called, cdepth, sindex, sindex_hi, dbin, dbin_hi, sweight, dweight, dtab, support, fwd, bwd, posterior, sites, b_offset, ctab, law, operators
):
    """Fill ``operators[l, s]`` for a subset of edge sites ``l >= 1`` whose survival bin lies in ``[b_offset, ...)``."""
    n_samples, _, n_off = fwd.shape
    n_chunk = sites.shape[0]
    full = support.shape[0] == 0
    n_classes = law.shape[1]
    blocks = (n_chunk + SITE_BLOCK - 1) // SITE_BLOCK
    for task in prange(n_samples * blocks):
        s, block = task // blocks, task % blocks
        d0 = dbin[s]
        d1 = dbin_hi[s]
        wd = dweight[s]
        edge = np.empty((n_off, n_off))
        log_vec = np.empty(n_off)
        p_prev = np.empty(n_off)
        flow = np.empty((n_classes, n_classes))
        marg = np.empty((n_classes,))
        targ = np.empty((n_classes,))
        for idx in range(block * SITE_BLOCK, min(n_chunk, (block + 1) * SITE_BLOCK)):
            l = sites[idx]
            current = n_off if full else support[s, l]
            previous = n_off if full else support[s, l - 1]
            b0 = sindex[l]
            b1 = sindex_hi[l]
            ws = sweight[l]
            total = 0.0
            for o in range(previous):
                n0 = cdepth[s, l - 1, o]
                for q in range(current):
                    tv = _interp_dtab(dtab, d0, d1, wd, b0, b1, ws, n0, cdepth[s, l, q])
                    value = fwd[s, l - 1, o] * tv * called[s, l, q] * bwd[s, l, q]
                    edge[o, q] = value
                    total += value
            if total >= _OFFSET_UNDERFLOW_GUARD:
                for o in range(previous):
                    for q in range(current):
                        edge[o, q] /= total
            else:
                top = -np.inf
                for o in range(previous):
                    fp = fwd[s, l - 1, o]
                    if fp <= 0.0:
                        continue
                    lfp = math.log(fp)
                    n0 = cdepth[s, l - 1, o]
                    for q in range(current):
                        tv = _interp_dtab(dtab, d0, d1, wd, b0, b1, ws, n0, cdepth[s, l, q])
                        cq = called[s, l, q]
                        bq = bwd[s, l, q]
                        if tv > 0.0 and cq > 0.0 and bq > 0.0:
                            lv = lfp + math.log(tv) + math.log(cq) + math.log(bq)
                            if lv > top:
                                top = lv
                if math.isfinite(top):
                    total = 0.0
                    for o in range(previous):
                        fp = fwd[s, l - 1, o]
                        lfp = math.log(fp) if fp > 0.0 else -np.inf
                        n0 = cdepth[s, l - 1, o]
                        for q in range(current):
                            tv = _interp_dtab(dtab, d0, d1, wd, b0, b1, ws, n0, cdepth[s, l, q])
                            cq = called[s, l, q]
                            bq = bwd[s, l, q]
                            if fp > 0.0 and tv > 0.0 and cq > 0.0 and bq > 0.0:
                                v = math.exp(lfp + math.log(tv) + math.log(cq) + math.log(bq) - top)
                            else:
                                v = 0.0
                            edge[o, q] = v
                            total += v
                    for o in range(previous):
                        for q in range(current):
                            edge[o, q] /= total
                else:
                    _normalise_offset_product(fwd[s, l - 1], bwd[s, l - 1], called[s, l - 1], previous, log_vec, p_prev)
                    for o in range(previous):
                        for q in range(current):
                            edge[o, q] = p_prev[o] * posterior[l, s, q]
            _class_flow(edge, cdepth[s, l - 1], cdepth[s, l], previous, current, ctab,
                        d0, d1, b0 - b_offset, b1 - b_offset, wd, ws, law, flow, marg, targ, operators[l, s])


@kernel(overloads=_OVERLOADS["_offset_support"], cache=True, parallel=True, nogil=True)
def _offset_support(posterior, minimum, span_tolerance, support):
    """Exclude a tail of at most span_tolerance / n_sites at each site of the pilot law."""
    n_sites, n_samples, pilot = posterior.shape
    local_tolerance = span_tolerance / n_sites
    blocks = (n_sites + SITE_BLOCK - 1) // SITE_BLOCK
    for task in prange(n_samples * blocks):
        s, block = task // blocks, task % blocks
        for site in range(block * SITE_BLOCK, min(n_sites, (block + 1) * SITE_BLOCK)):
            width = pilot
            tail = 0.0
            while width > minimum:
                tail += posterior[site, s, width - 1]
                if tail > local_tolerance:
                    break
                width -= 1
            support[s, site] = width


def offset_pilot_width(covering: np.ndarray, loss: float, parameters: ReadStateParameters) -> int:
    """Finite depth pilot, fixed by the library rather than by execution batches."""
    if loss == 0.0 or not covering.size:
        return parameters.offsets
    # Use continuous covering peak directly without depth_step rounding cliffs (D03-16).
    lost_mean = 2.0 * max(float(covering.max()), float(parameters.minimum_arrival_depth)) * float(loss)
    width = int(poisson.isf(parameters.loss_pilot_tail, lost_mean)) + parameters.loss_pilot_extra_offsets
    return max(parameters.offsets,
               min(parameters.loss_pilot_maximum_offsets, max(parameters.loss_pilot_minimum_offsets, width)))


def _fit_offsets(depth, covering, loss, tables, minimum_offsets, span_tail, *, saved_support=None, save_support=None):
    n_samples, n_sites = depth.shape
    adaptive = minimum_offsets < tables.offsets
    _, n_classes, _, law = _split_tables(tables.nmax, tables.minor)
    if n_sites == 0 or n_samples == 0:
        width = minimum_offsets if adaptive else tables.offsets
        return (
            np.empty((n_sites, n_samples, width), dtype=np.float64),
            np.empty((n_sites, n_samples, n_classes, n_classes), dtype=np.float64),
            np.empty((n_samples, n_sites, width), dtype=np.int64),
        )
    if tables._stream is not None:
        n_depths, batch_d, build_slice = tables._stream
        operators = np.empty((n_sites, n_samples, n_classes, n_classes), dtype=np.float64)
        # Pre-bucket sample indices by depth_bin once (O(N log N)) to avoid repeated O(N) flatnonzero scans,
        # and scatter directly into output arrays without retaining all batch chunks simultaneously (AUDIT-03:162, 177).
        dbin = np.asarray(tables.depth_bin, dtype=np.int64)
        order_s = np.argsort(dbin, kind="stable")
        offsets_d = np.searchsorted(dbin[order_s], np.arange(0, n_depths + 1, dtype=np.int64))
        cap = int(tables.nmax - tables.offsets)
        if not adaptive and n_samples > 0:
            cur_width = int(tables.offsets)
            posterior: np.ndarray | None = np.zeros((n_sites, n_samples, cur_width), dtype=np.float64)
            covering_depth: np.ndarray | None = np.empty((n_samples, n_sites, cur_width), dtype=np.int64)
        else:
            cur_width = 0
            posterior = None
            covering_depth = None
        filled = np.zeros(n_samples, dtype=np.bool_)
        for d0 in range(0, n_depths, batch_d):
            d1 = min(d0 + batch_d, n_depths)
            lo, hi = int(offsets_d[d0]), int(offsets_d[d1])
            if hi <= lo:
                continue
            sel = order_s[lo:hi]
            if batch_d > 1 and hi - lo > 1:
                sel = np.sort(sel)
            local_lo = np.ascontiguousarray(dbin[sel] - d0, dtype=np.int64)
            local_hi = (
                np.ascontiguousarray(tables.depth_bin_hi[sel] - d0, dtype=np.int64)
                if tables.depth_bin_hi is not None
                else None
            )
            local_w = (
                np.ascontiguousarray(tables.depth_weight_hi[sel], dtype=np.float64)
                if tables.depth_weight_hi is not None
                else None
            )
            sub_tables = build_slice(d0, d1, local_lo, local_hi, local_w)
            sub_post, sub_ops, sub_cov = _fit_offsets(
                depth[sel], covering[sel], loss, sub_tables, minimum_offsets, span_tail
            )
            operators[:, sel] = sub_ops
            del sub_ops, sub_tables
            w_sub = int(sub_post.shape[2])
            if posterior is None or covering_depth is None:
                cur_width = w_sub
                posterior = np.zeros((n_sites, n_samples, cur_width), dtype=np.float64)
                covering_depth = np.empty((n_samples, n_sites, cur_width), dtype=np.int64)
            elif w_sub > cur_width:
                new_post = np.zeros((n_sites, n_samples, w_sub), dtype=np.float64)
                new_post[:, :, :cur_width] = posterior
                posterior = new_post
                del new_post
                new_cov = np.empty((n_samples, n_sites, w_sub), dtype=np.int64)
                new_cov[:, :, :cur_width] = covering_depth
                covering_depth = new_cov
                del new_cov
                prev = np.flatnonzero(filled)
                if prev.size:
                    clamped_prev = np.minimum(np.asarray(depth[prev], dtype=np.int64), cap)
                    covering_depth[prev, :, cur_width:w_sub] = (
                        clamped_prev[:, :, None] + np.arange(cur_width, w_sub, dtype=np.int64)
                    )
                cur_width = w_sub
            posterior[:, sel, :w_sub] = sub_post
            covering_depth[sel, :, :w_sub] = sub_cov
            del sub_post, sub_cov
            if w_sub < cur_width:
                clamped = np.minimum(np.asarray(depth[sel], dtype=np.int64), cap)
                covering_depth[sel, :, w_sub:cur_width] = (
                    clamped[:, :, None] + np.arange(w_sub, cur_width, dtype=np.int64)
                )
            filled[sel] = True
        if posterior is None or covering_depth is None:
            posterior = np.zeros((n_sites, n_samples, 0), dtype=np.float64)
            covering_depth = np.empty((n_samples, n_sites, 0), dtype=np.int64)
        return posterior, operators, covering_depth
    covering_depth, called, start = _offset_inputs(depth, loss, tables)
    stream_classes = tables._class_stream is not None
    sindex, dtab, ctab = _stacked_tables(tables, classes=not stream_classes)
    dbin = np.ascontiguousarray(tables.depth_bin, dtype=np.int64)
    sindex_hi, sweight, dbin_hi, dweight = _interp_indices(tables, sindex, dbin)
    inputs = (
        np.ascontiguousarray(start),
        np.ascontiguousarray(called),
        np.ascontiguousarray(covering_depth),
        sindex,
        sindex_hi,
        dbin,
        dbin_hi,
        sweight,
        dweight,
        dtab,
    )
    support = np.empty((0, 0), dtype=np.int64)
    no_edges = np.empty((0, 0, 0, 0))
    no_classes = np.empty((0, 0, 0, 0, 0, 0))
    no_law = np.empty((0, 0))

    def fit(support, width, pairwise, class_tables, law_arr, operators):
        fwd = np.empty((n_samples, n_sites, width))
        bwd = np.empty_like(fwd)
        posterior = np.empty((n_sites, n_samples, width))
        with bounded_team(2 * n_samples):
            _offset_messages(*inputs, support, fwd, bwd)
        if tables._resident is not None and len(operators):
            _fill_resident_corners(tables._resident, covering_depth, sindex, sindex_hi, sweight, dbin, dbin_hi, dweight, support)
        with bounded_team(n_samples * _site_blocks(n_sites)):
            _offset_edges(*inputs[1:], support, fwd, bwd, posterior, pairwise, class_tables, law_arr, operators)
        return posterior

    if adaptive and saved_support is not None:
        support = np.ascontiguousarray(saved_support, dtype=np.int64)
    elif adaptive:
        pilot = fit(support, tables.offsets, no_edges, no_classes, no_law, no_edges)
        support = np.empty((n_samples, n_sites), dtype=np.int64)
        with bounded_team(n_samples * _site_blocks(n_sites)):
            _offset_support(pilot, minimum_offsets, span_tail, support)
        del pilot
        if save_support is not None:
            save_support(support)
    operators = np.empty((n_sites, n_samples, n_classes, n_classes))
    # Depths still use the pilot's table clip. The subsequent kernels need only the retained offsets.
    width = int(support.max(initial=minimum_offsets)) if adaptive else tables.offsets
    if stream_classes:
        fwd = np.empty((n_samples, n_sites, width))
        bwd = np.empty_like(fwd)
        posterior = np.empty((n_sites, n_samples, width))
        with bounded_team(2 * n_samples):
            _offset_messages(*inputs, support, fwd, bwd)
        with bounded_team(n_samples * _site_blocks(n_sites)):
            _offset_edges(*inputs[1:], support, fwd, bwd, posterior, no_edges, no_classes, no_law, no_edges)
        operators[0] = np.eye(n_classes, dtype=np.float64)
        n_bins, batch_b, build_class_slice = tables._class_stream  # type: ignore[misc]
        edge_bins = sindex[1:]
        site_order = np.argsort(edge_bins, kind="stable") + 1
        b_offsets = np.searchsorted(edge_bins[site_order - 1], np.arange(0, n_bins + 1, dtype=np.int64))
        for b0 in range(0, n_bins, batch_b):
            b1 = min(b0 + batch_b, n_bins)
            lo, hi = int(b_offsets[b0]), int(b_offsets[b1])
            if hi <= lo:
                continue
            sites_chunk = np.ascontiguousarray(site_order[lo:hi], dtype=np.int64)
            try:
                ctab_chunk = build_class_slice(
                    b0, b1, sites_chunk, covering_depth, sindex, sindex_hi, sweight, dbin, dbin_hi, dweight, support
                )
            except TypeError:
                ctab_chunk = build_class_slice(b0, b1)
            with bounded_team(n_samples * _site_blocks(len(sites_chunk))):
                _offset_operators_chunk(
                    *inputs[1:], support, fwd, bwd, posterior, sites_chunk, int(b0), ctab_chunk, law, operators
                )
            del ctab_chunk
        return posterior, operators, covering_depth[:, :, :width]
    posterior = fit(support, width, no_edges, ctab, law, operators)
    return posterior, operators, covering_depth[:, :, :width]


def offset_operators_fast(depth: np.ndarray, covering: np.ndarray, loss: float, tables: ReadTables):
    """Offset marginals and class operators using the fixed offset support."""
    return _fit_offsets(depth, covering, loss, tables, tables.offsets, 0.0)


def adaptive_offset_operators(depth: np.ndarray, covering: np.ndarray, loss: float, tables: ReadTables,
                              parameters: ReadStateParameters, *, saved_support=None, save_support=None):
    """Condition the pilot depth path on site supports and consume one joint edge law at a time.

    The pilot only needs site marginals to select the supports. Recompute the restricted joint path law before
    mixing its class operators, then return those operators, the retained marginals and their covering depths.
    Only the preliminary per-site widths are reusable on a matching resident depth grid. A streamed
    table builds its own supports in each depth group.
    """
    return _fit_offsets(depth, covering, loss, tables, parameters.offsets, parameters.loss_span_tail,
                        saved_support=saved_support, save_support=save_support)


@kernel(overloads=_OVERLOADS["_class_likelihood_slots"], cache=True, parallel=True, nogil=True)
def _class_likelihood_slots(called, alt, slots, deep):
    """Mark the distinct shallow count pairs in each sample."""
    n_samples, n_sites = called.shape
    for s in prange(n_samples):
        for l in range(n_sites):
            n = called[s, l]
            if n < deep:
                slots[s, n * deep + alt[s, l]] = 1


@kernel(overloads=_OVERLOADS["_class_likelihood_bases"], cache=True, parallel=True, nogil=True)
def _class_likelihood_bases(rows, pairs, error, cls, within, deep, base):
    """Tabulate split sums once per distinct (sample, called depth, ALT count) using precomputed log-factorials,
    closed-form homozygotes (Vandermonde identity), and heterozygote mirror symmetry mixed[1,0,c1] = mixed[0,1,n-c1]."""
    n_offsets = base.shape[1]
    n_classes = base.shape[3]
    nmax = cls.shape[0] - 1
    lg_size = (nmax if nmax > deep else deep) + 2
    lg = np.empty(lg_size, dtype=np.float64)
    for m in range(lg_size):
        lg[m] = math.lgamma(m + 1.0)
    has_cls = np.zeros((nmax + 1, n_classes), dtype=np.uint8)
    for total in range(nmax + 1):
        for first in range(total + 1):
            if within[total, first] > 0.0:
                has_cls[total, cls[total, first]] = 1
    for k in prange(len(rows)):
        s = rows[k]
        n, a = pairs[k] // deep, pairs[k] % deep
        e = error[s]
        lp0 = -np.inf if e == 0.0 else math.log(e)
        lp1 = -np.inf if e == 1.0 else math.log(1.0 - e)
        # Homozygous configurations depend only on (n, a, e) via Vandermonde: Bin(a; n, p).
        # Floor finite shallow log-likelihoods well above float64 subnormal underflow (~-708) so tiny error rates
        # never zero hom00/hom11 or distort own_count_ratios while staying << 1e-10 for e -> 0+ continuity.
        l_hom00 = lg[n] - lg[a] - lg[n - a] + (0.0 if a == 0 else a * lp0) + (0.0 if n == a else (n - a) * lp1)
        l_hom11 = lg[n] - lg[a] - lg[n - a] + (0.0 if a == 0 else a * lp1) + (0.0 if n == a else (n - a) * lp0)
        hom00 = math.exp(l_hom00 if l_hom00 >= -600.0 else -600.0) if math.isfinite(l_hom00) else 0.0
        hom11 = math.exp(l_hom11 if l_hom11 >= -600.0 else -600.0) if math.isfinite(l_hom11) else 0.0
        # Heterozygous (0, 1) mixed table in max-shifted log-space with the same -600 finite floor as hom00/hom11
        # so tiny error rates never underflow mixed01 relative to hom00/hom11 (D03-15); (1, 0) is mixed01[n - c1].
        mixed01 = np.empty(n + 1, dtype=np.float64)
        for c1 in range(n + 1):
            c2 = n - c1
            j_lo = 0 if a <= c2 else a - c2
            j_hi = c1 if c1 < a else a
            top_m = -np.inf
            for j in range(j_lo, j_hi + 1):
                r = a - j
                lv = (
                    lg[c1] - lg[j] - lg[c1 - j]
                    + (0.0 if j == 0 else j * lp0)
                    + (0.0 if c1 == j else (c1 - j) * lp1)
                    + lg[c2] - lg[r] - lg[c2 - r]
                    + (0.0 if r == 0 else r * lp1)
                    + (0.0 if c2 == r else (c2 - r) * lp0)
                )
                if lv > top_m:
                    top_m = lv
            if math.isfinite(top_m):
                acc = 0.0
                for j in range(j_lo, j_hi + 1):
                    r = a - j
                    lv = (
                        lg[c1] - lg[j] - lg[c1 - j]
                        + (0.0 if j == 0 else j * lp0)
                        + (0.0 if c1 == j else (c1 - j) * lp1)
                        + lg[c2] - lg[r] - lg[c2 - r]
                        + (0.0 if r == 0 else r * lp1)
                        + (0.0 if c2 == r else (c2 - r) * lp0)
                    )
                    if math.isfinite(lv):
                        acc += math.exp(lv - top_m)
                l_mix = top_m + math.log(acc)
                mixed01[c1] = math.exp(l_mix if l_mix >= -600.0 else -600.0)
            else:
                mixed01[c1] = 0.0
        prev_total = -1
        for o in range(n_offsets):
            total = n + o
            if total > nmax:
                total = nmax
            if n > total:
                continue
            if total == prev_total:
                for g in range(4):
                    for m in range(n_classes):
                        base[k, o, g, m] = base[k, o - 1, g, m]
                continue
            prev_total = total
            for m in range(n_classes):
                if has_cls[total, m]:
                    base[k, o, 0, m] = hom00
                    base[k, o, 3, m] = hom11
            if total == 0:
                member = cls[0, 0]
                base[k, o, 1, member] += mixed01[0]
                base[k, o, 2, member] += mixed01[0]
                continue
            log_all = lg[total] - lg[n] - lg[total - n]
            for first in range(total + 1):
                w = within[total, first]
                if w == 0.0:
                    continue
                member = cls[total, first]
                second = total - first
                c1_lo = 0 if n <= second else n - second
                c1_hi = first if first < n else n
                base_log = lg[first] + lg[second] - log_all
                s01 = 0.0
                s10 = 0.0
                for c1 in range(c1_lo, c1_hi + 1):
                    c2 = n - c1
                    draw = math.exp(base_log - lg[c1] - lg[first - c1] - lg[c2] - lg[second - c2])
                    s01 += draw * mixed01[c1]
                    s10 += draw * mixed01[c2]
                base[k, o, 1, member] += w * s01
                base[k, o, 2, member] += w * s10


@kernel(overloads=_OVERLOADS["_class_likelihoods_blocks"], cache=True, parallel=True, nogil=True)
def _class_likelihoods_blocks(called, alt, error, posterior, law, slots, base, deep, out):
    """Normalise a site's class-conditional offsets and contract with its tabulated split likelihoods."""
    n_samples, n_sites = called.shape
    n_offsets, n_classes = posterior.shape[2], law.shape[1]
    nmax = law.shape[0] - 1
    blocks = (n_sites + SITE_BLOCK - 1) // SITE_BLOCK
    for task in prange(n_samples * blocks):
        s, block = task // blocks, task % blocks
        e = error[s]
        lp0 = -np.inf if e == 0.0 else math.log(e)
        lp1 = -np.inf if e == 1.0 else math.log(1.0 - e)
        log_p = (lp0, lp1)
        log_q = (lp1, lp0)
        weights = np.empty((n_offsets, n_classes))
        for l in range(block * SITE_BLOCK, min(n_sites, (block + 1) * SITE_BLOCK)):
            a, n = alt[s, l], called[s, l]
            for g in range(4):
                for c in range(n_classes):
                    out[s, l, g, c] = 0.0
            if n >= deep:
                _deep_site(out, s, l, n, a, log_p, log_q, n_classes, posterior, law, nmax)
                continue
            k = slots[s, n * deep + a]
            for o in range(n_offsets):
                for c in range(n_classes):
                    weights[o, c] = posterior[l, s, o] * law[min(n + o, nmax), c]
            for c in range(n_classes):
                total = weights[0, c]
                for o in range(1, n_offsets):
                    total += weights[o, c]
                if total > 0.0:
                    for o in range(n_offsets):
                        weights[o, c] /= total
            for o in range(n_offsets):
                for g in range(4):
                    for c in range(n_classes):
                        out[s, l, g, c] += weights[o, c] * base[k, o, g, c]


@kernel(overloads=_OVERLOADS["_compose_kernel"], cache=True, parallel=True, nogil=True)
def _compose_kernel(operators, sites, out):
    """compose_operators' products over independent sample and kept-site blocks: out[index] = operators[sites[index - 1] + 1] @ ... @
    operators[sites[index]], each matrix product summed over the inner index in order (as the reference's einsum)."""
    n_samples, n_classes = operators.shape[1], operators.shape[2]
    blocks = (len(sites) + SITE_BLOCK - 1) // SITE_BLOCK
    for task in prange(n_samples * blocks):
        s, block = task // blocks, task % blocks
        product = np.empty((n_classes, n_classes))
        work = np.empty((n_classes, n_classes))
        if block == 0:
            for i in range(n_classes):
                for j in range(n_classes):
                    out[0, s, i, j] = 1.0 if i == j else 0.0
        for index in range(max(1, block * SITE_BLOCK), min(len(sites), (block + 1) * SITE_BLOCK)):
            for i in range(n_classes):
                for j in range(n_classes):
                    product[i, j] = operators[sites[index - 1] + 1, s, i, j]
            for site in range(sites[index - 1] + 2, sites[index] + 1):
                for i in range(n_classes):
                    for k in range(n_classes):
                        acc = 0.0
                        for y in range(n_classes):
                            acc += product[i, y] * operators[site, s, y, k]
                        work[i, k] = acc
                for i in range(n_classes):
                    for k in range(n_classes):
                        product[i, k] = work[i, k]
            for i in range(n_classes):
                for j in range(n_classes):
                    out[index, s, i, j] = product[i, j]


def compose_operators_fast(operators: np.ndarray, kept: np.ndarray) -> np.ndarray:
    """Compose kept-site intervals in parallel, preserving the products and their summation order."""
    sites = np.flatnonzero(kept).astype(np.int64)
    n_samples, n_classes = operators.shape[1], operators.shape[2]
    out = np.empty((len(sites), n_samples, n_classes, n_classes))
    if len(sites) == 0:
        return out
    with bounded_team(n_samples * _site_blocks(len(sites))):
        _compose_kernel(np.ascontiguousarray(operators, dtype=np.float64), sites, out)
    return out


def split_sums(called, alt, error, offsets, tables):
    """(slots [S, deep * deep], sums [K, offsets, 4, C]): class_likelihoods_fast's split sums, tabulated once per
    distinct (sample, called depth, ALT count) of the shallow sites. An entry whose called depth plus offset lies
    within the tables' depth range depends on its sample's error, the counts and the offset alone: deeper tables and
    more offsets give the same entries."""
    called = np.ascontiguousarray(called, dtype=np.int64)
    alt = np.ascontiguousarray(alt, dtype=np.int64)
    n_samples = called.shape[0]
    error = np.array(np.broadcast_to(np.asarray(error, dtype=np.float64), (n_samples,)))
    cls, n_classes, within, _ = _split_tables(tables.nmax, tables.minor)
    deep = int(tables.deep)
    slots = np.zeros((n_samples, deep * deep), dtype=np.int64)
    with bounded_team(n_samples):
        _class_likelihood_slots(called, alt, slots, deep)
    rows, pairs = np.nonzero(slots)
    slots[rows, pairs] = np.arange(len(rows))
    bases = np.zeros((len(rows), offsets, 4, n_classes))
    if len(rows):
        with bounded_team(len(rows)):
            _class_likelihood_bases(np.ascontiguousarray(rows), np.ascontiguousarray(pairs), error, cls, within,
                                    deep, bases)
    return slots, bases


def class_likelihoods_fast(ref, alt, error, posterior, tables, split=None):
    """Tabulate the split sums over observed count pairs, then score independent sample and site blocks. ``split``:
    split_sums of these samples over a span holding these sites, with at least the posterior's offsets."""
    called = np.ascontiguousarray(ref + alt, dtype=np.int64)
    alt = np.ascontiguousarray(alt, dtype=np.int64)
    n_samples, n_sites = called.shape
    error = np.array(np.broadcast_to(np.asarray(error, dtype=np.float64), (n_samples,)))
    _, n_classes, _, law = _split_tables(tables.nmax, tables.minor)
    deep = int(tables.deep)
    slots, bases = split_sums(called, alt, error, posterior.shape[2], tables) if split is None else split
    out = np.empty((n_samples, n_sites, 4, n_classes))
    with bounded_team(n_samples * _site_blocks(n_sites)):
        _class_likelihoods_blocks(called, alt, error, np.ascontiguousarray(posterior), law, slots, bases, deep, out)
    return out


# ------------------------------------------------------------------------------------------------ libraries


# Bound per-worker float64 lag-pair gather buffers in _correlation_curves (8 rows x 65536 x 8 B = 4 MiB per side).
_CORRELATION_PAIR_CHUNK = 65536


def _correlation_curves(depth, positions, lags, *, map_work=map, rows=None):
    """[S, lags] each sample's correlation of called depths (NaN if a lag has no pairs).

    Keeps ``depth`` in its native dtype (avoiding a full-array int32 -> float64 copy) and optionally restricts to
    row indices ``rows`` without copying ``depth[rows]``. Lag pairs are processed in bounded ``float64`` chunks via
    Chan's parallel covariance merge so peak scratch is O(workers * _CORRELATION_PAIR_CHUNK) rather than O(N L).
    """
    depth = np.asarray(depth)
    row_idx = np.arange(len(depth), dtype=np.int64) if rows is None else np.asarray(rows, dtype=np.int64)
    if len(row_idx) == 0:
        return np.empty((0, len(lags)), dtype=np.float64)

    def paired_columns(lag):
        j_r = np.searchsorted(positions, positions + lag, side="left")
        valid_r = j_r < len(positions)
        j_l = np.searchsorted(positions, positions - lag, side="right") - 1
        valid_l = j_l >= 0
        left = np.concatenate((np.flatnonzero(valid_r), np.flatnonzero(valid_l)))
        right = np.concatenate((j_r[valid_r], j_l[valid_l]))
        return left, right

    columns = list(map_work(paired_columns, lags))
    pair_chunk = max(1, int(_CORRELATION_PAIR_CHUNK))

    def correlate(rb):
        n_rows = len(rb)
        out = np.full((n_rows, len(columns)), np.nan, dtype=np.float64)
        if n_rows == 0:
            return out
        contiguous = bool(int(rb[0]) >= 0 and rb[-1] - rb[0] + 1 == n_rows and (n_rows == 1 or np.all(rb[1:] == rb[:-1] + 1)))
        r_sel = slice(int(rb[0]), int(rb[-1]) + 1) if contiguous else rb[:, None]
        for k, (left, right) in enumerate(columns):
            n_pairs = int(left.size)
            if not n_pairs:
                continue
            n_tot = 0
            mean_a = mean_b = m2a = m2b = cab = None
            for p0 in range(0, n_pairs, pair_chunk):
                p1 = min(n_pairs, p0 + pair_chunk)
                l_c = left[p0:p1]
                r_c = right[p0:p1]
                if contiguous:
                    a = np.asarray(depth[r_sel, l_c], dtype=np.float64)
                    b = np.asarray(depth[r_sel, r_c], dtype=np.float64)
                else:
                    a = np.asarray(depth[r_sel, l_c[None, :]], dtype=np.float64)
                    b = np.asarray(depth[r_sel, r_c[None, :]], dtype=np.float64)
                m_c = p1 - p0
                ma = a.mean(axis=1)
                mb = b.mean(axis=1)
                a = a - ma[:, None]
                b = b - mb[:, None]
                vaa = (a * a).sum(axis=1)
                vbb = (b * b).sum(axis=1)
                vab = (a * b).sum(axis=1)
                if n_tot == 0:
                    n_tot = m_c
                    mean_a, mean_b, m2a, m2b, cab = ma, mb, vaa, vbb, vab
                else:
                    new_n = n_tot + m_c
                    da = ma - mean_a
                    db = mb - mean_b
                    scale = (float(n_tot) * float(m_c)) / float(new_n)
                    w_c = float(m_c) / float(new_n)
                    mean_a = mean_a + da * w_c
                    mean_b = mean_b + db * w_c
                    m2a = m2a + vaa + da * da * scale
                    m2b = m2b + vbb + db * db * scale
                    cab = cab + vab + da * db * scale
                    n_tot = new_n
            inv_n = 1.0 / float(n_tot)
            out[:, k] = (cab * inv_n) / np.sqrt((m2a * inv_n) * (m2b * inv_n) + 1e-300)
        return out

    # Bound the scratch per item with several rows per block without duplicating depth.
    blocks = [rb for rb in np.array_split(row_idx, max(1, (len(row_idx) + 7) // 8)) if len(rb)]
    return np.concatenate(list(map_work(correlate, blocks)), axis=0)


def _two_means(curves, lags, seed_lag, iterations):
    """Two groups by two-means on the samples' correlation curves over lags with at least two finite samples:
    missing entries inside retained columns are imputed to the column median so one sample's missing lag
    cannot drop an entire lag column or abruptly switch the seed lag (D03-10)."""
    finite = np.isfinite(curves)
    keep = finite.sum(axis=0) >= 2
    if not keep.any():
        return np.zeros(len(curves), dtype=np.int64)
    curves = np.asarray(curves[:, keep], dtype=np.float64).copy()
    fin_k = finite[:, keep]
    if not fin_k.all():
        for j in range(curves.shape[1]):
            col_fin = fin_k[:, j]
            if not col_fin.all():
                curves[~col_fin, j] = float(np.median(curves[col_fin, j]))
    seed_index = list(lags).index(seed_lag)
    seed = (int(np.flatnonzero(keep).tolist().index(seed_index)) if keep[seed_index]
            else int(np.argmax(curves.var(axis=0))))
    seed_col = curves[:, seed]
    lo, hi = float(seed_col.min()), float(seed_col.max())
    seed_tol = 1e-12 * max(1.0, abs(lo), abs(hi))
    centre = np.stack(
        [curves[seed_col <= lo + seed_tol].mean(axis=0), curves[seed_col >= hi - seed_tol].mean(axis=0)],
        axis=0,
    )
    group = np.zeros(len(curves), dtype=np.int64)
    for _ in range(iterations):
        dist2 = ((curves[:, None, :] - centre[None]) ** 2).sum(axis=2)
        d0, d1 = dist2[:, 0], dist2[:, 1]
        tie_tol = 1e-12 * np.maximum(1.0, np.maximum(d0, d1))
        tied = np.abs(d0 - d1) <= tie_tol
        group = np.where(d1 < d0, 1, 0).astype(np.int64)
        if np.any(tied):
            mid_seed = 0.5 * (centre[0, seed] + centre[1, seed])
            delta_seed = centre[1, seed] - centre[0, seed]
            signed = (seed_col - mid_seed) * delta_seed
            group = np.where(tied, np.where(signed > 1e-12, 1, 0), group).astype(np.int64)
        if len(np.unique(group)) < 2:
            return group
        centre = np.array([curves[group == k].mean(axis=0) for k in (0, 1)])
    return group


def library_groups(depth, positions, contig: str, parameters: ReadStateParameters, estimator: Callable, z: float,
                   *, map_work=map, pooled=None, adjust_law=None):
    """(library int64[N], survivals list[ReadSurvival | None], log, strengths): samples grouped into sequencing
    libraries by their read sharing. ``estimator(depth, positions, contig)`` is the evidence stage's read-sharing
    estimator (science.evidence.read_sharing.read_sharing). Divisive: a candidate split of a group by two-means on
    the samples' depth-correlation curves is accepted only if both parts have library_minimum_samples samples, their
    read-sharing
    estimates differ beyond noise (beyond ``z``, the run's family-wise z*, at some lag bin) AND their fitted survival
    laws (each detected at ``z``) differ
    materially (max over library_gaps_bp > library_survival_tolerance). Significance alone splits one library by depth
    with this much data; one group is the outcome when the curves agree. With several libraries each library's
    survival is fitted on its own samples; with one the list holds None (the caller's all-sample fit applies). ``log``
    records every candidate split (level, sizes, contrast z, survival difference, accepted, each part's largest
    excess / SE and fit status); ``strengths`` each library's bin_summary of its own estimate (None for a single
    library: the caller's record). With a pooled (estimate, law), adjust_law corrects each terminal law and
    each parent used for shrinkage before combining them. The caller handles a single unsplit root."""
    # Keep native dtype (typically int32 from stages.painting.read_state) to avoid a full-array float64 upcast
    # and let read_sharing use its native int32 path; _correlation_curves widens only bounded pair chunks.
    depth = np.asarray(depth)
    positions = np.asarray(positions, dtype=np.int64)
    threshold = float(z)
    lags = tuple(int(lag) for lag in parameters.library_lags_bp)
    gaps = np.asarray(parameters.library_gaps_bp, dtype=np.float64)
    log = []

    def _row_slice(indices: np.ndarray) -> np.ndarray:
        if len(indices) and int(indices[0]) >= 0 and indices[-1] - indices[0] + 1 == len(indices) and (
            len(indices) == 1 or bool(np.all(indices[1:] == indices[:-1] + 1))
        ):
            return depth[int(indices[0]):int(indices[-1]) + 1]
        return depth[indices]

    def adjusted(members, estimate, law):
        if adjust_law is None:
            return law, None
        return adjust_law(law, members, estimate)

    def divide(members, level, estimate=None, fitted=None):
        def leaf():
            if level == 0:
                return [(members, None, None, None)]
            law, check = adjusted(members, estimate, fitted)
            return [(members, estimate, law, check)]

        if level >= parameters.library_levels or len(members) < 2 * parameters.library_minimum_samples:
            return leaf()
        g = _two_means(_correlation_curves(depth, positions, lags, map_work=map_work, rows=members), lags,
                       int(parameters.library_seed_lag_bp), int(parameters.library_iterations))
        a, b = members[g == 0], members[g == 1]
        if min(len(a), len(b)) < parameters.library_minimum_samples:
            return leaf()
        sa = estimator(_row_slice(a), positions, contig)
        sb = estimator(_row_slice(b), positions, contig)
        ea, eb = np.asarray(sa.excess, float), np.asarray(sb.excess, float)
        va, vb = np.asarray(sa.standard_error, float), np.asarray(sb.standard_error, float)
        ok = np.isfinite(ea) & np.isfinite(eb) & np.isfinite(va) & np.isfinite(vb) & (va > 0.0) & (vb > 0.0)
        split = float(np.max(np.abs(ea - eb)[ok] / np.sqrt(va[ok] ** 2 + vb[ok] ** 2 + 1e-300))) if ok.any() else 0.0
        fa = fit_survival(sa, parameters, threshold)
        fb = fit_survival(sb, parameters, threshold)
        difference = float(np.max(np.abs(fa.survival(gaps) - fb.survival(gaps))))
        accepted = split > threshold and difference > parameters.library_survival_tolerance
        log.append(dict(level=level, sizes=(int(len(a)), int(len(b))), z=round(split, 4),
                        survival_difference=round(difference, 4), accepted=bool(accepted),
                        parts_max_z=(round(strongest_bin(sa), 4), round(strongest_bin(sb), 4)),
                        parts_status=(fa.status, fb.status)))
        if not accepted:
            return leaf()
        # Smooth hierarchical shrinkage of split children toward their parent pooled law across the acceptance
        # boundaries (split in [z*, 1.5*z*] and difference in [tol, 1.5*tol]) eliminates the jump from 1 pooled
        # law to 2 unshrunk child laws (D03-10), while staying exact for strongly separated libraries.
        tol = float(parameters.library_survival_tolerance)
        w_split = _smoothstep((split - threshold) / max(0.5 * threshold, 1.0)) * _smoothstep(
            (difference - tol) / max(0.5 * tol, 0.05)
        )
        # Shrink the complete descendant fits, including any loss correction.
        # A strong second split must not undo the first level's pooling.
        children = divide(a, level + 1, sa, fa) + divide(b, level + 1, sb, fb)
        if w_split >= 1.0:
            return children
        if level == 0:
            if pooled is None:
                estimate = estimator(_row_slice(members), positions, contig)
                fitted = fit_survival(estimate, parameters, threshold)
            else:
                estimate, fitted = pooled
        parent, _ = adjusted(members, estimate, fitted)
        return [(rows, own, _blend_survival(parent, law, w_split, parameters), check)
                for rows, own, law, check in children]

    groups = divide(np.arange(depth.shape[0]), 0)
    library = np.empty(depth.shape[0], dtype=np.int64)
    survivals, strengths = [], []
    for k, (members, estimate, fitted, check) in enumerate(groups):
        library[members] = k
        if len(groups) > 1:
            survivals.append(fitted)
            summary = bin_summary(estimate)
            if adjust_law is not None:
                summary["zero_loss_check"] = check
            strengths.append(summary)
        else:
            survivals.append(None)
            strengths.append(None)
    return library, survivals, log, strengths
