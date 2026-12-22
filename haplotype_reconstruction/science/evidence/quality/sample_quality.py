"""Per-library, per-contig quality exclusion from founder construction: a private-allele mixture test for a foreign
minor-read component, with an explicit model of local artefacts.

Foreign DNA at read fraction alpha < 1/2 in a library shows, at a site where the foreign genome carries an allele the
library's own genome lacks, a minor-read fraction a = alpha (foreign homozygote) or alpha/2 (foreign heterozygote), at
the same a wherever on the genome such sites fall. A library's own private heterozygous allele shows its heterozygote
balance instead, its errors a small rate of their own, and a local artefact (a collapsed repeat, a mismapped paralog,
a private haplotype tract with mapping bias) whatever fraction it has, in a few places.

**Eligible cells.** At the biallelic SNPs that pass the site filter's quality rules r1-r4 (whole analysed cohort),
the cohort-minor allele has the smaller read total. Ties use the contig's canonical allele order. A library carries it
when its k minor reads of depth d are improbable as errors at the scale of the cohort, P(K >= k | d, e) <= q / (N - 1)
with K ~ Binomial(d, e), e the contig's clean wrong-allele rate (r3's eps0) and q ``carrier_tail_level``. A cell
(library, site) is eligible when the library is observed there and no other library carries the minor allele; every
eligible cell enters, k = 0 included.

**Composite weights.** Nearby cells of a library share reads. Each eligible cell weighs 1 / (1 + the sum of phi over
the library's other eligible cells within the contig's read-sharing range), phi(d) the contig's estimated read sharing
at distance d (science.evidence.read_sharing; 4.21, replacing a fixed 1,000 bp window): a working weight for this
selected mixture score, not its covariance. Without measured sharing every weight is 1.

**Cell model.** a_min, the larger of ``minimum_foreign_fraction`` / 2 and the clean error rate times the error
separation (so own errors stay resolvable; a noisy library is tested above a higher floor, not refused), is the
smallest foreign-allele amplitude tested. An eligible cell in
depth class j (the library's eligible-cell depth quantiles, ``heterozygote_depth_classes`` of them) has minor reads k
with probability

    x0(k) = sum_u pi_ju Bin(k; d, eps_u) + sum_v w_jv BB(k; d, h_v^o, rho_v)          (no foreign component)
    x1(k) = the same + c Bin(k; d, a),   a in (a_min, a_hi]                               (foreign component)

* eps_u: the library's own error distribution, a free mixture over a log grid from e / 10 to a_min, per depth class;
* own private heterozygotes: beta-binomial components with ALT mean h_v (r4's h0, or the ends and middle of r4's
  balance interval when r4's labelling is unresolved) and latent dispersion rho_v on a fixed grid (latent SD up to
  0.1 at h = 1/2); a private REF allele uses 1 - h_v with the same rho_v, so both tails are modelled alike in both
  orientations (a complemented library gives the same likelihood);
* c: the foreign-component share within the non-artefact mixture, common to depth classes and regions;
  its marginal share in region R is (1 - pi_R) c;
* a: the foreign allele's read fraction on G log-spaced values over (a_min, a_hi], a_hi = f min(h_lo, 1 - h_hi) / 2
  (f ``heterozygote_floor_ratio``); grosser contamination is fitted at that ceiling.

**Local artefacts.** The contig's passing sites are cut into ``artefact_regions`` contiguous regions of equal site
counts. In region R a cell is, with probability pi_R, a local artefact (a collapsed repeat, a mismapped paralog, a
private haplotype tract with mapping or reference bias) whose minor fraction is its own, uniform on [0, 1], so that its
k is uniform on 0..d: A(k) = 1 / (d + 1). Each region's artefact share pi_R is free, under both hypotheses:

    L = prod_R max_{pi_R} prod_{b in R} [(1 - pi_R) x(b) + pi_R A(b)]^n_b,   x = x0 (H0) or x1 (H1).

The foreign fraction a and non-artefact share c are common; the marginal foreign weight (1 - pi_R) c varies by
region. A flag pools evidence across eligible cells; it does not require each region to support contamination.
Empty or ineligible regions provide no penalty. Local excesses can be absorbed by pi_R, but this is not guaranteed:
a short private tract can dominate when other regions supply little eligible information, and dispersed artefacts
with different fractions can fit the foreign component better than the uniform artefact law. The uniform law and
region count are working modelling choices, not biological guarantees.

**Statistic and working threshold.** T = max over the grid of 2 (log L(H1, a) - log L(H0)), each maximised over the
mixture weights, c and the regions' pi_R by expectation-maximisation (the M-step is the concave mixture-weight problem
with each cell weighted by its posterior of being an ordinary, non-artefact cell; each fraction is fitted from the
previous fraction's weights and from the null's, the better fit kept). A library is flagged when T >= u_N,
P(chi2_1 >= u_N) = 2 q / (G N): the boundary law (chi2_0 + chi2_1) / 2 of one foreign fraction, Bonferroni over the G
fractions and the N libraries. That level is nominal only for a regular, correctly specified likelihood of independent
windows; the composite weights, mixing weights on their boundary, the artefact components and misspecification break
it, so u_N is a working threshold whose clean false-flag rate is measured on simulated libraries, not a certified
level.

**What a flag means.** A pooled likelihood preference for the foreign-component model above a_min over the fitted
error, own-heterozygote and artefact mixture. It excludes the library from founder construction on the contig;
it is not a contamination diagnosis. Elevated own error, biased private alleles and tens of dispersed,
variable-fraction artefacts can also trigger exclusion. Physical tract length alone gives no safety boundary.
Foreign DNA shared with analysed libraries can evade private-allele QC; donors concentrated in few regions can
be absorbed by artefact shares. The reported foreign_share interpolates c locally around an interior maximum. Reported artefact
shares describe the null; they are not parts of one fitted decomposition. Fitted fractions are not calibrated
contamination estimates. No labels, pedigree, benchmark or cohort-relative scale enter; the decision is per contig.

Inherited-segment diagnostic (never a flag): near-private carrier cells (the library and at most one partner carry
the allele, carriers as above) whose reads favour the heterozygous fraction over h/2 at even odds, grouped per
(sample, partner) into fragment events and into regions of events less than segment_gap_bp apart; regions with at
least segment_minimum_events such events are reported for unflagged samples, with the cell count and minor-read
fractions of all the pair's near-private cells in the region.

On the contig where it is flagged, a sample's evidence leaves founder construction
(``ContigEvidence.founder_view``) and the r5 carrier count; read calibration, painting, pedigree, family phase and
recombination use every sample's evidence. Painting and later stages keep its reads, but that does not restore
founder-panel support lost by the exclusion.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace

import numpy as np
from numba import get_num_threads, prange
from scipy.optimize import brentq
from scipy.stats import binom, chi2, ncx2

from haplotype_reconstruction.contracts.evidence import InheritedSegment, SampleQualityDecision
from haplotype_reconstruction.core import ties
from haplotype_reconstruction.core.kernels import bounded_team, kernel
from haplotype_reconstruction.core.ties import TieCount, TieCounts

from .parameters import (
    POSITIVE_WEIGHT_FLOOR,
    REGION_SHARE_CEILING_GAP,
    SAMPLE_DETECTION_AMPLITUDE_TOLERANCE,
    SAMPLE_DETECTION_POWER,
    WEIGHT_DAMPING_CEILING,
    WEIGHT_DAMPING_FLOOR,
    WEIGHT_DAMPING_GROWTH,
    WEIGHT_DAMPING_SHRINK,
    WEIGHT_GAIN_TOLERANCE,
    SampleQualityParameters,
)
from .parameters import (
    SAMPLE_AMBIGUOUS_BALANCE as _AMBIGUOUS_BALANCE,
)
from .parameters import (
    SAMPLE_CHUNK_SITES as _CHUNK_SITES,
)
from .parameters import (
    SAMPLE_CODE as _CODE,
)
from .parameters import (
    SAMPLE_EM_ITERATIONS as _EM_ITERATIONS,
)
from .parameters import (
    SAMPLE_EM_TOLERANCE as _EM_TOLERANCE,
)
from .parameters import (
    SAMPLE_ERROR_GRID_BOTTOM as _ERROR_GRID_BOTTOM,
)
from .parameters import (
    SAMPLE_ERROR_SEPARATION as _ERROR_SEPARATION,
)
from .parameters import (
    SAMPLE_FOREIGN_GRID as _FOREIGN_GRID,
)
from .parameters import (
    SAMPLE_HET_DISPERSION_GRID as _HET_DISPERSION_GRID,
)
from .parameters import (
    SAMPLE_M_STEP_ITERATIONS as _M_STEP_ITERATIONS,
)
from .parameters import (
    SAMPLE_MINIMUM_FOREIGN_RANGE as _MINIMUM_FOREIGN_RANGE,
)
from .parameters import (
    SAMPLE_REDUCE_ENTRIES as _REDUCE_ENTRIES,
)
from .parameters import (
    SAMPLE_SHARE_FLOOR as _SHARE_FLOOR,
)
from .parameters import (
    SAMPLE_WEIGHT_START as _WEIGHT_START,
)


def _smoothstep(val: float) -> float:
    """Monotone C^1 cubic smoothstep clamped to [0, 1]."""
    s = min(max(float(val), 0.0), 1.0)
    return s * s * (3.0 - 2.0 * s)


_CARRIER_TAIL_RATIO = 3.0
_LOG_CARRIER_BAND = math.log(_CARRIER_TAIL_RATIO * _CARRIER_TAIL_RATIO)
_ERROR_GRID_STEPS = 12
_CONTAMINATION_HALF_WIDTH = 6.0


def contamination_posterior(
    lrt: np.ndarray,
    threshold: float | None,
    *,
    half_width: float = _CONTAMINATION_HALF_WIDTH,
) -> np.ndarray:
    """Smooth C^1 contamination weight in [0, 1] centered at ``threshold`` (D03-01).

    Returns 0.0 for lrt <= threshold - half_width (or non-finite / missing threshold), 1.0 for
    lrt >= threshold + half_width, and a cubic smoothstep in between (0.5 at lrt == threshold).
    """
    arr = np.asarray(lrt, dtype=np.float64)
    if threshold is None or not np.isfinite(threshold) or half_width <= 0.0:
        return np.zeros_like(arr, dtype=np.float64)
    lo = float(threshold) - float(half_width)
    span = 2.0 * float(half_width)
    s = np.clip((arr - lo) / span, 0.0, 1.0)
    out = s * s * (3.0 - 2.0 * s)
    return np.where(np.isfinite(arr), out, 0.0)


def balance_support(
    balance: Mapping,
    *,
    artefact_separation: float | None = None,
) -> tuple[tuple[float, float], str | None]:
    """The own-heterozygote balance interval from r4's record, and r4's reason when it is widened.

    Smoothly widens (h0, h0) toward (min(h0, artefact_mean), max(h0, artefact_mean)) as r4 approaches
    unresolved class labelling, uncertified gradient, or a 50/50 clean/artefact split (D03-17),
    remaining exact (h0, h0) on well-separated certified cohorts and strictly REF/ALT reflection equivariant."""
    h0 = float(balance["h0"])
    reason = balance.get("reason") or ""
    artefact_mean = balance.get("artefact_mean")
    if artefact_mean is None:
        return (h0, h0), None
    other = float(artefact_mean)
    explicit_amb = reason.startswith(_AMBIGUOUS_BALANCE)
    if explicit_amb:
        return (min(h0, other), max(h0, other)), reason
    w_amb = 0.0
    scale = float(balance.get("separation_scale") or 0.0)
    if scale > 0.0:
        sep_raw = balance.get("artefact_separation") if artefact_separation is None else artefact_separation
        sep = 3.0 if sep_raw is None else float(sep_raw)
        ramp_width = 1.0 if sep >= 1.0 else max(0.25 * sep, 1e-12)
        z_lab = (abs(h0 - 0.5) - abs(other - 0.5)) / scale
        w_lab = _smoothstep((z_lab - (sep - ramp_width)) / ramp_width)
    else:
        w_lab = 0.0
    pg = balance.get("projected_gradient")
    if pg is not None and np.isfinite(pg):
        w_cert = _smoothstep((math.log10(max(float(pg), 1e-30)) - (-8.5)) / 0.5)
    else:
        w_cert = 0.0
    pi_clean = balance.get("pi_clean")
    if pi_clean is not None and np.isfinite(pi_clean):
        w_pi = _smoothstep((0.55 - float(pi_clean)) / 0.05)
    else:
        w_pi = 0.0
    w_amb = 1.0 - (1.0 - w_lab) * (1.0 - w_cert) * (1.0 - w_pi)
    if w_amb <= 0.0:
        return (h0, h0), None
    other_eff = h0 + w_amb * (other - h0)
    return (min(h0, other_eff), max(h0, other_eff)), None


# ---------------------------------------------------------------------------------------------
# Carriers, eligible cells and the inherited-segment cells
# ---------------------------------------------------------------------------------------------


def carrier_thresholds(max_depth: int, error_rate: float, level: float) -> np.ndarray:
    """Smallest k with P(K >= k | d, e) <= level for each depth d = 0..max_depth (d + 1: never a carrier).

    Vectorised bisection on the binomial tail, which decreases in k: O(D log D)."""
    depth = np.arange(max_depth + 1)
    low = np.ones(len(depth), np.int64)
    high = depth + 1
    while np.any(low < high):
        middle = (low + high) // 2
        ok = (binom.sf(middle - 1, depth, error_rate) <= level) & (middle <= depth)
        active = low < high
        high = np.where(active & ok, middle, high)
        low = np.where(active & ~ok, middle + 1, low)
    return low


def _region_anchors(passing_positions, regions) -> np.ndarray:
    """Symmetric fixed-count quantile anchor positions float64[R] for linear-hat spatial profiles (D03-41).

    Uses ``R = min(int(regions), n)`` without any odd-site parity bump (eliminating the 16 <-> 17 region
    count jump on ``±1`` passing site) while preserving exact chromosome-mirror symmetry for every ``(n, R)``
    pair via linear interpolation between adjacent anchors.
    """
    pos = np.asarray(passing_positions, dtype=np.float64)
    n = len(pos)
    if n <= 1 or int(regions) <= 1 or float(pos[-1] - pos[0]) <= 0.0:
        return np.array([float(pos[0])], dtype=np.float64) if n >= 1 else np.zeros(0, dtype=np.float64)
    r = min(int(regions), n)
    p_lo = float(pos[0])
    p_hi = float(pos[-1])
    span = p_hi - p_lo
    d_left = pos - p_lo
    d_right = p_hi - pos
    grid = np.arange(n, dtype=np.float64)
    idx = ((np.arange(r, dtype=np.float64) + 0.5) / float(r)) * float(n - 1)
    a_left = np.interp(idx, grid, d_left)
    a_right = np.interp(idx, grid, d_right[::-1])[::-1]
    anchors = p_lo + 0.5 * (a_left + (span - a_right))
    anchors = np.unique(np.maximum.accumulate(anchors))
    return np.ascontiguousarray(anchors, dtype=np.float64)


def _region_weights(anchors: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(r0, w0, r1, w1)`` linear-hat region membership weights for ``positions`` on ``anchors`` (D03-41).

    Every position receives weights ``w0 + w1 == 1.0`` across adjacent anchor regions ``(r0, r1)``, continuous
    in position and exact under chromosome mirroring for both even and odd region counts.
    """
    n = len(positions)
    r = len(anchors)
    if r <= 1 or n == 0:
        zeros = np.zeros(n, dtype=np.int64)
        return zeros, np.ones(n, dtype=np.float64), zeros, np.zeros(n, dtype=np.float64)
    x = np.asarray(positions, dtype=np.float64)
    below = x <= anchors[0]
    above = x >= anchors[-1]
    idx = np.searchsorted(anchors, x, side="right") - 1
    r0 = np.where(below, 0, np.where(above, r - 2, np.clip(idx, 0, r - 2))).astype(np.int64)
    r1 = r0 + 1
    a0 = anchors[r0]
    a1 = anchors[r1]
    denom = a1 - a0
    alpha = np.where(denom > 0.0, np.clip((x - a0) / np.where(denom > 0.0, denom, 1.0), 0.0, 1.0), 0.0)
    alpha = np.where(below, 0.0, np.where(above, 1.0, alpha))
    w0 = 1.0 - alpha
    w1 = alpha
    return r0, w0, r1, w1


@kernel(overloads="i64[1]:ro, i64[1]*6, f64[1], f64[1]", cache=True, parallel=True, nogil=True)
def _binned_sums(position, block_start, block_stop, block_first, block_end, lower, upper, weights, out):
    """out[c] = sum over bins b of weights[b] x (number of the other cells of c's sample at distance [lower[b],
    upper[b]) bp from c), for cells sorted by (sample, position). The read-sharing curve is constant on each bin, so
    this is the sum of phi over c's neighbours (4.22 EVQ: the earlier pair loop's cost grew with the cells inside the
    reach).

    Block i holds cells [block_start[i], block_stop[i]) of one sample whose cells are [block_first[i], block_end[i]).
    Within a block, every bin's four endpoints (left and right, near and far) start by bisection and then only move
    forward, so time is O(cells x bins + blocks x bins x log cells), independent of the width in bp. Blocks are
    independent (parallel over blocks)."""
    for i in prange(len(block_start)):
        start, stop, first, end = block_start[i], block_stop[i], block_first[i], block_end[i]
        x0 = position[start]
        for b in range(len(weights)):
            low, high, weight = lower[b], upper[b], weights[b]
            # left neighbours at distance [low, high): positions in (x - high, x - low], or (x - high, x) for the first
            # bin, whose distance-0 cells (the cell itself, and a duplicate position) the right side counts
            strict = low == 0
            left_low = first + np.searchsorted(position[first:end], x0 - high, side="right")
            if strict:
                left_high = first + np.searchsorted(position[first:end], x0, side="left")
            else:
                left_high = first + np.searchsorted(position[first:end], x0 - low, side="right")
            # right neighbours: positions in [x + low, x + high)
            right_low = first + np.searchsorted(position[first:end], x0 + low, side="left")
            right_high = first + np.searchsorted(position[first:end], x0 + high, side="left")
            for c in range(start, stop):
                x = position[c]
                while left_low < end and position[left_low] <= x - high:
                    left_low += 1
                while left_high < end and (position[left_high] < x if strict else position[left_high] <= x - low):
                    left_high += 1
                while right_low < end and position[right_low] < x + low:
                    right_low += 1
                while right_high < end and position[right_high] < x + high:
                    right_high += 1
                count = left_high - left_low + right_high - right_low
                if strict:
                    count -= 1  # the cell itself, at distance 0 on the right side
                out[c] += count * weight


@kernel(overloads="i64[1]:ro, f64[1]:ro, f64[1]:ro, i64[1]*6, f64[1], f64[1]", cache=True, parallel=True, nogil=True)
def _binned_sums_weighted(
    position, prefix_w, self_excl, block_start, block_stop, block_first, block_end, lower, upper, weights, out
):
    """Weighted counterpart of ``_binned_sums`` using prefix sums of per-cell eligibility weights (D03-18/D03-40).

    ``prefix_w`` has length ``len(position) + 1`` with ``prefix_w[0] == 0.0`` and ``prefix_w[i + 1] - prefix_w[i]``
    equal to cell ``i``'s eligibility weight; ``self_excl[c]`` is subtracted when ``lower[b] == 0`` so each cell
    (or split 50/50 site pair) excludes its own physical site weight at distance 0."""
    for i in prange(len(block_start)):
        start, stop, first, end = block_start[i], block_stop[i], block_first[i], block_end[i]
        x0 = position[start]
        for b in range(len(weights)):
            low, high, weight = lower[b], upper[b], weights[b]
            strict = low == 0
            left_low = first + np.searchsorted(position[first:end], x0 - high, side="right")
            if strict:
                left_high = first + np.searchsorted(position[first:end], x0, side="left")
            else:
                left_high = first + np.searchsorted(position[first:end], x0 - low, side="right")
            right_low = first + np.searchsorted(position[first:end], x0 + low, side="left")
            right_high = first + np.searchsorted(position[first:end], x0 + high, side="left")
            for c in range(start, stop):
                x = position[c]
                while left_low < end and position[left_low] <= x - high:
                    left_low += 1
                while left_high < end and (position[left_high] < x if strict else position[left_high] <= x - low):
                    left_high += 1
                while right_low < end and position[right_low] < x + low:
                    right_low += 1
                while right_high < end and position[right_high] < x + high:
                    right_high += 1
                total = (prefix_w[left_high] - prefix_w[left_low]) + (prefix_w[right_high] - prefix_w[right_low])
                if strict:
                    total -= self_excl[c]
                    if total < 0.0:
                        total = 0.0
                out[c] += total * weight


_BLOCKS_PER_THREAD = 4
"""Work blocks per thread for the binned sums: a sample's cells are split into blocks so the sum runs in parallel over
cells rather than samples (a cohort of fewer samples than threads, or one deep sample, would otherwise idle threads)."""


def _sum_blocks(sample, threads):
    """Blocks (start, stop, first, end) over cells sorted by sample: each sample's run split into about equal blocks of
    at least one cell, about ``_BLOCKS_PER_THREAD`` per thread overall."""
    n = len(sample)
    edges = np.flatnonzero(np.r_[True, sample[1:] != sample[:-1], True])
    first, end = edges[:-1], edges[1:]
    target = max(1, -(-n // max(1, threads * _BLOCKS_PER_THREAD)))
    pieces = np.maximum(1, -(-(end - first) // target))
    owner = np.repeat(np.arange(len(first)), pieces)
    within = np.arange(len(owner)) - np.repeat(np.cumsum(pieces) - pieces, pieces)
    length = end[owner] - first[owner]
    start = first[owner] + (within * length) // pieces[owner]
    stop = first[owner] + ((within + 1) * length) // pieces[owner]
    return (np.ascontiguousarray(start, dtype=np.int64), np.ascontiguousarray(stop, dtype=np.int64),
            np.ascontiguousarray(first[owner], dtype=np.int64), np.ascontiguousarray(end[owner], dtype=np.int64))


_HIST_KEY_DTYPE = np.dtype(
    [("sample", np.int64), ("region", np.int64), ("orientation", np.int64), ("d", np.int64), ("k", np.int64)]
)
_BIN_KEY_DTYPE = np.dtype([("o", np.int64), ("d", np.int64), ("k", np.int64)])
_MAX_SAMPLE_REGION = (np.iinfo(np.int64).max // (2 * _CODE * _CODE))


def _decode_packed_hist(code: np.ndarray, regions: int) -> np.ndarray:
    """Decode packed int64 histogram codes into structured keys without loss."""
    out = np.empty(len(code), dtype=_HIST_KEY_DTYPE)
    out["k"] = code % _CODE
    rest = code // _CODE
    out["d"] = rest % _CODE
    rest //= _CODE
    out["orientation"] = rest % 2
    rest //= 2
    out["sample"] = rest // regions
    out["region"] = rest % regions
    return out


class _Collector:
    """One pass over position-ordered tiles: per-library weighted histograms of eligible cells (sample, region,
    orientation, depth, minor reads) and the near-private carrier cells of the segment report. Eligible cells within
    the read-sharing reach of the last site seen wait for later tiles, so every cell's neighbour count is complete when
    it is weighted; complete cells are weighted once they outnumber the cells they are weighted against."""

    def __init__(
        self,
        n_samples,
        error_rate,
        level,
        heterozygote_balance,
        read_sharing,
        region_bounds,
        *,
        reverse=False,
        region_anchors=None,
    ):
        self.reverse = ties.reverse_conventions(reverse)
        self.n = n_samples
        self.error_rate, self.level = error_rate, level
        self.balance = heterozygote_balance
        edges, bins, reach = read_sharing.consumer_curve()
        self.edges = np.ascontiguousarray(edges, dtype=np.int64)
        self.phi = np.ascontiguousarray(bins, dtype=np.float64)
        # Each cell's neighbour weight sums phi over the bins below the fitted range (the whole curve when the range is
        # unresolved) and, separately, over the conservative tail bins of the first omitted octave.
        molecular_reach = int(reach) if read_sharing.applied_tail is None else int(read_sharing.range_bp)
        lower = self.edges[:-1]
        bin_weight = np.where(lower < molecular_reach, self.phi, 0.0)
        if read_sharing.applied_tail is not None:
            tail = np.zeros(len(self.phi), bool)
            tail[np.flatnonzero(read_sharing.applied_tail)] = True
            bin_weight = bin_weight + np.where(tail, self.phi, 0.0)
        used = np.flatnonzero(bin_weight != 0.0)
        self.bin_lower = np.ascontiguousarray(lower[used], dtype=np.int64)
        self.bin_upper = np.ascontiguousarray(self.edges[used + 1], dtype=np.int64)
        self.bin_weight = np.ascontiguousarray(bin_weight[used], dtype=np.float64)
        # Bound the buffering/sorting lag window to the actual nonzero phi_bins span: no bin reads
        # neighbours at distance >= max(bin_upper), and empty nonzero bins always yield weight 1.
        self.reach = int(self.bin_upper.max()) if len(self.bin_upper) else 0
        if region_anchors is not None:
            self.anchors = np.asarray(region_anchors, dtype=np.float64)
            self.bounds = self.anchors
            self.regions = max(1, len(self.anchors))
            self._use_anchors = True
        else:
            self.anchors = None
            self.bounds = region_bounds
            self.regions = len(region_bounds) + 1
            self._use_anchors = False
        self.context = (
            np.zeros(0, np.int64),
            np.zeros(0, np.int64),
            np.zeros(0, np.float64),
        )  # (sample, position, cell_weight) of cells weighed last
        self.table = carrier_thresholds(255, error_rate, level)
        self._table_lo = carrier_thresholds(255, error_rate, min(1.0, level * _CARRIER_TAIL_RATIO))
        self._table_hi = carrier_thresholds(255, error_rate, level / _CARRIER_TAIL_RATIO)
        self._p_cache: dict[tuple[int, int], float] = {}
        self.observed = np.zeros(n_samples, np.int64)
        self.eligible = np.zeros(n_samples, np.int64)
        self.minor_cells = np.zeros(n_samples, np.int64)
        self.codes, self.weights, self.entries, self.pending_entries = [], [], 0, 0
        self._structured = int(n_samples) * int(self.regions) > _MAX_SAMPLE_REGION
        self.open = []  # position-ordered chunks of (sample, pos, orient, d, k, cell_w, self_excl)
        self.open_cells = 0
        self._ready_chunk = self._ready_pos = self._ready_cells = 0
        self._ready_boundary: int | None = None
        self.columns = [[] for _ in range(8)]
        self.passing_sites = self.contributing = self.tied = 0

    def _ensure_tables(self, deepest: int) -> None:
        if deepest >= len(self.table):
            new_max = max(deepest, 2 * len(self.table))
            self.table = carrier_thresholds(new_max, self.error_rate, self.level)
            self._table_lo = carrier_thresholds(new_max, self.error_rate, min(1.0, self.level * _CARRIER_TAIL_RATIO))
            self._table_hi = carrier_thresholds(new_max, self.error_rate, self.level / _CARRIER_TAIL_RATIO)

    def _soft_carrier_prob(self, d_val: int, k_val: int) -> float:
        key = (d_val, k_val)
        cached = self._p_cache.get(key)
        if cached is not None:
            return cached
        tail = float(binom.sf(k_val - 1, d_val, self.error_rate))
        if tail <= 0.0:
            val = 1.0
        else:
            hi_level = self.level * _CARRIER_TAIL_RATIO
            val = _smoothstep((math.log(hi_level) - math.log(tail)) / _LOG_CARRIER_BAND)
        self._p_cache[key] = val
        return val

    def _orientation_soft_eligibility(self, observed, dep, minor, site_mask):
        """Compute smooth non-carrier-elsewhere eligibility weight ``w_elig[site, sample]`` in [0, 1]
        plus compact O(L) site summaries ``(n_hard, hard_id, log_soft)`` for strip-mode parity (D03-18)."""
        m, n = dep.shape
        w_elig = np.zeros((m, n), dtype=np.float64)
        n_hard = np.zeros(m, dtype=np.int32)
        sc_dtype = np.int64 if n >= 2**31 else np.int32
        hard_id = np.full(m, -1, dtype=sc_dtype)
        log_soft = np.zeros(m, dtype=np.float64)
        if not np.any(site_mask):
            return w_elig, n_hard, hard_id, log_soft
        active = observed & site_mask[:, None]
        is_hard = active & (minor >= self._table_hi[dep])
        is_soft = active & (minor >= self._table_lo[dep]) & ~is_hard
        n_hard = is_hard.sum(axis=1, dtype=np.int32)
        one_hard = site_mask & (n_hard == 1)
        if np.any(one_hard):
            hard_id[one_hard] = np.argmax(is_hard[one_hard], axis=1).astype(sc_dtype)
        # Only sites with n_hard <= 1 can have positive eligibility weight.
        cand = site_mask & (n_hard <= 1)
        log1m = np.zeros((m, n), dtype=np.float64)
        soft_s, soft_n = np.nonzero(is_soft & cand[:, None])
        if len(soft_s):
            for si, ni in zip(soft_s.tolist(), soft_n.tolist(), strict=True):
                p_c = self._soft_carrier_prob(int(dep[si, ni]), int(minor[si, ni]))
                if p_c >= 1.0:
                    # Treat exact boundary 1.0 as hard carrier.
                    is_hard[si, ni] = True
                elif p_c > 0.0:
                    lv = math.log1p(-p_c)
                    log1m[si, ni] = lv
                    log_soft[si] += lv
            # Refresh n_hard / hard_id only if any soft cell hit exact 1.0.
            n_hard_new = is_hard.sum(axis=1, dtype=np.int32)
            if not np.array_equal(n_hard_new, n_hard):
                n_hard = n_hard_new
                hard_id.fill(-1)
                one_hard = site_mask & (n_hard == 1)
                if np.any(one_hard):
                    hard_id[one_hard] = np.argmax(is_hard[one_hard], axis=1).astype(sc_dtype)
                cand = site_mask & (n_hard <= 1)
        zero_hard = cand & (n_hard == 0)
        if np.any(zero_hard):
            zh_sites = np.flatnonzero(zero_hard)
            obs_zh = observed[zh_sites]
            diff_log = log_soft[zh_sites, None] - log1m[zh_sites]
            w_elig[zh_sites] = np.where(obs_zh, np.exp(np.minimum(diff_log, 0.0)), 0.0)
        one_hard = cand & (n_hard == 1)
        if np.any(one_hard):
            oh_sites = np.flatnonzero(one_hard)
            oh_samples = hard_id[oh_sites]
            w_elig[oh_sites, oh_samples] = np.exp(np.minimum(log_soft[oh_sites], 0.0))
        return w_elig, n_hard, hard_id, log_soft

    def _reduce(self):
        if len(self.codes) > 1:
            code, weight = np.concatenate(self.codes), np.concatenate(self.weights)
            unique, inverse = np.unique(code, return_inverse=True)
            self.codes, self.weights = [unique], [np.bincount(inverse, weights=weight)]
        self.entries = sum(len(code) for code in self.codes)
        self.pending_entries = 0

    def _weigh(
        self,
        sample,
        position,
        orientation,
        d,
        k,
        neighbours,
        *,
        cell_weight=None,
        self_excl=None,
        presorted: bool = False,
    ):
        """Histogram eligible cells, each weighing ``cell_w / (1 + sum of cell_w_m * phi over its library's other
        eligible cells within reach)``, reducing identically to unweighted counts when ``cell_w == 1``."""
        if not len(sample):
            return
        cw = np.ones(len(sample), dtype=np.float64) if cell_weight is None else np.asarray(cell_weight, dtype=np.float64)
        se = cw if self_excl is None else np.asarray(self_excl, dtype=np.float64)
        if self._use_anchors:
            assert self.anchors is not None
            r0, rw0, r1, rw1 = _region_weights(self.anchors, position)
            region_pairs = ((r0, rw0), (r1, rw1))
        else:
            reg_hard = np.searchsorted(self.bounds, position, side="right").astype(np.int64)
            region_pairs = ((reg_hard, np.ones(len(sample), dtype=np.float64)),)
        if self.reach > 0:
            if presorted and not len(neighbours[0]):
                sums = np.zeros(len(sample), dtype=np.float64)
                sorted_position = np.ascontiguousarray(position, dtype=np.int64)
                sorted_position.flags.writeable = False
                prefix_w = np.empty(len(sample) + 1, dtype=np.float64)
                prefix_w[0] = 0.0
                np.cumsum(cw, out=prefix_w[1:])
                prefix_w.flags.writeable = False
                se_ro = np.ascontiguousarray(se, dtype=np.float64)
                se_ro.flags.writeable = False
                blocks = _sum_blocks(sample, get_num_threads())
                with bounded_team(len(blocks[0])):
                    _binned_sums_weighted(
                        sorted_position, prefix_w, se_ro, *blocks, self.bin_lower, self.bin_upper, self.bin_weight, sums
                    )
                weight = cw / (1.0 + sums)
            else:
                nbr_w = neighbours[2] if len(neighbours) > 2 else np.ones(len(neighbours[0]), dtype=np.float64)
                all_sample = np.concatenate((neighbours[0], sample))
                all_position = np.concatenate((neighbours[1], position))
                all_cw = np.concatenate((nbr_w, cw))
                all_se = np.concatenate((nbr_w, se))
                order = np.lexsort((all_position, all_sample))
                sums = np.zeros(len(order), dtype=np.float64)
                sorted_position = np.ascontiguousarray(all_position[order], dtype=np.int64)
                sorted_position.flags.writeable = False
                prefix_w = np.empty(len(order) + 1, dtype=np.float64)
                prefix_w[0] = 0.0
                np.cumsum(all_cw[order], out=prefix_w[1:])
                prefix_w.flags.writeable = False
                se_ro = np.ascontiguousarray(all_se[order], dtype=np.float64)
                se_ro.flags.writeable = False
                blocks = _sum_blocks(all_sample[order], get_num_threads())
                with bounded_team(len(blocks[0])):
                    _binned_sums_weighted(
                        sorted_position, prefix_w, se_ro, *blocks, self.bin_lower, self.bin_upper, self.bin_weight, sums
                    )
                shared = np.empty(len(order), dtype=np.float64)
                shared[order] = sums
                weight = cw / (1.0 + shared[len(neighbours[0]):])
        else:
            weight = cw
        if int(d.min()) < 0 or int(k.min()) < 0:
            raise ValueError("eligible cell depths and minor counts must be non-negative")
        exceeds = self._structured or int(d.max()) >= _CODE or int(k.max()) >= _CODE
        if exceeds and not self._structured:
            self._structured = True
            if self.codes:
                self.codes = [_decode_packed_hist(c, self.regions) for c in self.codes]
        # D03-41: distribute each cell's weight linearly across adjacent anchor regions (or hard cut in legacy test mode).
        for reg_arr, frac_arr in region_pairs:
            pos_mask = frac_arr > 0.0
            if not np.any(pos_mask):
                continue
            if bool(np.all(pos_mask)):
                s_p, reg_p, o_p, d_p, k_p = sample, reg_arr, orientation, d, k
                w_p = weight * frac_arr
            else:
                s_p = sample[pos_mask]
                reg_p = reg_arr[pos_mask]
                o_p = orientation[pos_mask]
                d_p = d[pos_mask]
                k_p = k[pos_mask]
                w_p = weight[pos_mask] * frac_arr[pos_mask]
            if self._structured:
                code = np.empty(len(s_p), dtype=_HIST_KEY_DTYPE)
                code["sample"] = s_p
                code["region"] = reg_p
                code["orientation"] = o_p
                code["d"] = d_p
                code["k"] = k_p
            else:
                code = (((s_p * self.regions + reg_p) * 2 + o_p) * _CODE + d_p) * _CODE + k_p
            unique, where = np.unique(code, return_inverse=True)
            self.codes.append(unique)
            self.weights.append(np.bincount(where, weights=w_p))
            self.entries += len(unique)
            self.pending_entries += len(unique)
        base = len(self.codes[0]) if len(self.codes) > 1 else 0
        if self.pending_entries > max(_REDUCE_ENTRIES, base):
            self._reduce()

    def add(self, alt, dep, positions, *, record_open: bool = True):
        """alt, dep: int64 (sites, samples) of consecutive passing sites; positions: int64[sites], increasing.

        When ``record_open=False``, updates cohort counters and near-private carrier records without buffering
        eligible cells into ``self.open``, returning compact O(L) site eligibility summaries for a second
        sample-strip pass.
        """
        n = self.n
        self.passing_sites += len(positions)
        if not len(positions):
            if not record_open:
                sc_dtype = np.int64 if n >= 2**31 else np.int32
                return (
                    np.zeros(0, dtype=np.bool_),
                    np.zeros(0, dtype=np.bool_),
                    np.zeros(0, dtype=np.int32),
                    np.empty(0, dtype=sc_dtype),
                    np.zeros(0, dtype=np.float64),
                    np.zeros(0, dtype=np.int32),
                    np.empty(0, dtype=sc_dtype),
                    np.zeros(0, dtype=np.float64),
                )
            return None
        deepest = int(dep.max())
        self._ensure_tables(deepest)
        ref = dep - alt
        alt_total, ref_total = alt.sum(axis=1), ref.sum(axis=1)
        has_minor = alt_total != ref_total
        equal = (alt_total == ref_total) & (alt_total > 0)
        minor_is_alt = alt_total < ref_total
        minor = np.where(minor_is_alt[:, None], alt, ref)
        observed = dep > 0
        self.observed += observed.sum(axis=0)
        threshold = self.table[dep]
        carrier = observed & has_minor[:, None] & (minor >= threshold)
        carriers = carrier.sum(axis=1)
        # Smooth continuous non-carrier-elsewhere eligibility weight (D03-18) + symmetric 0.5/0.5 split
        # across both orientations on exact 50/50 read-total sites (D03-40).
        w_main, nh_main, hid_main, ls_main = self._orientation_soft_eligibility(observed, dep, minor, has_minor)
        if np.any(equal):
            w_eq_alt, nh_eq_alt, hid_eq_alt, ls_eq_alt = self._orientation_soft_eligibility(observed, dep, alt, equal)
            w_eq_ref, nh_eq_ref, hid_eq_ref, ls_eq_ref = self._orientation_soft_eligibility(observed, dep, ref, equal)
            w_eq_alt *= 0.5
            w_eq_ref *= 0.5
            w_eq_tot = w_eq_alt + w_eq_ref
        else:
            sc_dtype = np.int64 if n >= 2**31 else np.int32
            w_eq_alt = w_eq_ref = w_eq_tot = None
            nh_eq_alt = np.zeros(len(positions), dtype=np.int32)
            hid_eq_alt = np.full(len(positions), -1, dtype=sc_dtype)
            ls_eq_alt = np.zeros(len(positions), dtype=np.float64)
            nh_eq_ref = np.zeros(len(positions), dtype=np.int32)
            hid_eq_ref = np.full(len(positions), -1, dtype=sc_dtype)
            ls_eq_ref = np.zeros(len(positions), dtype=np.float64)

        # Combine soft eligibility counts for reporting (exact integer match whenever weights are 0/1).
        soft_elig_main = w_main > 0.0
        self.eligible += (w_main >= 0.5).sum(axis=0)
        self.minor_cells += ((w_main >= 0.5) & (minor > 0)).sum(axis=0)
        if w_eq_tot is not None:
            self.eligible += (w_eq_tot >= 0.5).sum(axis=0)
            self.minor_cells += (((w_eq_alt > 0.0) & (alt > 0)) | ((w_eq_ref > 0.0) & (ref > 0))).sum(axis=0)

        if record_open:
            parts = []
            site, sample = np.nonzero(soft_elig_main)
            if len(site):
                w_c = w_main[site, sample]
                parts.append(
                    (
                        sample.astype(np.int64),
                        positions[site].astype(np.int64),
                        minor_is_alt[site].astype(np.int64),
                        dep[site, sample].astype(np.int64),
                        minor[site, sample].astype(np.int64),
                        w_c,
                        w_c,
                    )
                )
            if w_eq_tot is not None:
                s_a, n_a = np.nonzero(w_eq_alt > 0.0)
                if len(s_a):
                    parts.append(
                        (
                            n_a.astype(np.int64),
                            positions[s_a].astype(np.int64),
                            np.ones(len(s_a), dtype=np.int64),
                            dep[s_a, n_a].astype(np.int64),
                            alt[s_a, n_a].astype(np.int64),
                            w_eq_alt[s_a, n_a],
                            w_eq_tot[s_a, n_a],
                        )
                    )
                s_r, n_r = np.nonzero(w_eq_ref > 0.0)
                if len(s_r):
                    parts.append(
                        (
                            n_r.astype(np.int64),
                            positions[s_r].astype(np.int64),
                            np.zeros(len(s_r), dtype=np.int64),
                            dep[s_r, n_r].astype(np.int64),
                            ref[s_r, n_r].astype(np.int64),
                            w_eq_ref[s_r, n_r],
                            w_eq_tot[s_r, n_r],
                        )
                    )
            if len(parts) == 1:
                cells = parts[0]
            elif len(parts) > 1:
                # Preserve position ordering across merged main and exact-50/50 split cells.
                merged = tuple(np.concatenate([p[idx] for p in parts]) for idx in range(7))
                ord_p = np.argsort(merged[1], kind="mergesort")
                cells = tuple(col[ord_p] for col in merged)
            else:
                cells = (
                    np.zeros(0, np.int64),
                    np.zeros(0, np.int64),
                    np.zeros(0, np.int64),
                    np.zeros(0, np.int64),
                    np.zeros(0, np.int64),
                    np.zeros(0, np.float64),
                    np.zeros(0, np.float64),
                )
            if len(cells[0]):
                self.open.append(cells)
                self.open_cells += len(cells[0])
            if self.reach > 0:
                boundary = int(positions[-1]) - self.reach
                if self._ready_boundary is not None and boundary < self._ready_boundary:
                    self._ready_chunk = self._ready_pos = self._ready_cells = 0
                self._ready_boundary = boundary
                while self._ready_chunk < len(self.open):
                    pos = self.open[self._ready_chunk][1]
                    n_pos = len(pos)
                    if self._ready_pos < n_pos:
                        if int(pos[-1]) < boundary:
                            self._ready_cells += n_pos - self._ready_pos
                        else:
                            step = int(np.searchsorted(pos[self._ready_pos :], boundary, side="left"))
                            self._ready_pos += step
                            self._ready_cells += step
                            break
                    self._ready_chunk += 1
                    self._ready_pos = 0
                ready = self._ready_cells
            else:
                ready = self.open_cells
            if ready and ready >= len(self.context[0]) + self.open_cells - ready:
                all_open = tuple(np.concatenate(columns) for columns in zip(*self.open, strict=True))
                complete = np.zeros(len(all_open[0]), bool)
                complete[:ready] = True
                self._weigh(
                    all_open[0][:ready],
                    all_open[1][:ready],
                    all_open[2][:ready],
                    all_open[3][:ready],
                    all_open[4][:ready],
                    self._neighbours(all_open, complete),
                    cell_weight=all_open[5][:ready],
                    self_excl=all_open[6][:ready],
                )
                rest = tuple(column[ready:].copy() for column in all_open)
                self.open = [rest] if len(rest[0]) else []
                self.open_cells = len(rest[0])
                self._ready_chunk = self._ready_pos = self._ready_cells = 0

        # Both collection modes count an exact split if either orientation
        # contributed a positive-weight minor read.
        minor_elig_site = (soft_elig_main & (minor > 0)).any(axis=1)
        if w_eq_tot is not None:
            minor_elig_site |= (((w_eq_alt > 0.0) & (alt > 0)) | ((w_eq_ref > 0.0) & (ref > 0))).any(axis=1)

        # Near-private carriers (at most two per site) for the inherited-segment report.
        near = np.flatnonzero((carriers >= 1) & (carriers <= 2))
        has_cells = np.zeros(len(positions), bool)
        has_cells[near] = True
        has_cells[minor_elig_site] = True
        alt_carriers = (observed & (alt >= threshold)).sum(axis=1)
        ref_carriers = (observed & (ref >= threshold)).sum(axis=1)
        contributing_tie = equal & (has_cells | (alt_carriers <= 2) | (ref_carriers <= 2))
        self.contributing += int((has_cells | contributing_tie).sum())
        self.tied += int(contributing_tie.sum())
        site_n, sample_n = np.nonzero(carrier[near])
        site_n = near[site_n]
        partner = np.full(len(site_n), -1, np.int64)
        first = np.flatnonzero((carriers[site_n] == 2) & np.r_[True, site_n[1:] != site_n[:-1]])
        partner[first] = sample_n[first + 1]
        partner[first + 1] = sample_n[first]
        shared = partner >= 0
        partner_k = np.zeros(len(site_n), np.int64)
        partner_d = np.zeros(len(site_n), np.int64)
        partner_k[shared] = minor[site_n[shared], partner[shared]]
        partner_d[shared] = dep[site_n[shared], partner[shared]]
        values = (
            minor[site_n, sample_n].astype(float),
            dep[site_n, sample_n].astype(float),
            np.where(minor_is_alt[site_n], self.balance, 1.0 - self.balance),
            positions[site_n],
            sample_n,
            partner,
            partner_k,
            partner_d,
        )
        for column, value in zip(self.columns, values, strict=False):
            column.append(value)
        if not record_open:
            # Pack non-equal summary into (nh_a, hid_a, ls_a) and equal-ref summary into (nh_r, hid_r, ls_r).
            nh_a = np.where(equal, nh_eq_alt, nh_main)
            hid_a = np.where(equal, hid_eq_alt, hid_main)
            ls_a = np.where(equal, ls_eq_alt, ls_main)
            return minor_is_alt, equal, nh_a, hid_a, ls_a, nh_eq_ref, hid_eq_ref, ls_eq_ref
        return None

    def _neighbours(self, cells, complete):
        """The other cells a complete cell can reach: the left context and the open (not yet complete) cells."""
        open_cells = ~complete
        neighbours = (
            np.concatenate((self.context[0], cells[0][open_cells])),
            np.concatenate((self.context[1], cells[1][open_cells])),
            np.concatenate((self.context[2], cells[5][open_cells])),
        )
        if self.reach > 0 and complete.any():
            merged = (
                np.concatenate((self.context[0], cells[0][complete])),
                np.concatenate((self.context[1], cells[1][complete])),
                np.concatenate((self.context[2], cells[5][complete])),
            )
            earliest = int(cells[1][open_cells].min()) if open_cells.any() else int(cells[1][complete].max())
            keep = merged[1] >= earliest - self.reach
            self.context = (merged[0][keep], merged[1][keep], merged[2][keep])
        return neighbours

    def finish(self):
        if self.open:
            all_open = tuple(np.concatenate(columns) for columns in zip(*self.open, strict=True))
            self._weigh(
                all_open[0],
                all_open[1],
                all_open[2],
                all_open[3],
                all_open[4],
                self.context,
                cell_weight=all_open[5],
                self_excl=all_open[6],
            )
        self._reduce()
        weight = self.weights[0] if self.weights else np.zeros(0)
        if self._structured:
            if self.codes:
                code = self.codes[0]
                histogram = (
                    code["sample"].copy(),
                    code["region"].copy(),
                    code["orientation"].copy(),
                    code["d"].copy(),
                    code["k"].copy(),
                    weight,
                )
            else:
                empty = np.zeros(0, np.int64)
                histogram = (empty, empty, empty, empty, empty, weight)
        else:
            code = self.codes[0] if self.codes else np.zeros(0, np.int64)
            k = code % _CODE
            rest = code // _CODE
            d = rest % _CODE
            rest //= _CODE
            orientation = rest % 2
            rest //= 2
            # sorted by (sample, region, orientation, depth, minor reads)
            histogram = (rest // self.regions, rest % self.regions, orientation, d, k, weight)
        dtypes = (float, float, float, np.int64, np.int64, np.int64, np.int64, np.int64)
        cells = tuple(
            np.concatenate(column) if column else np.empty(0, dtype)
            for column, dtype in zip(self.columns, dtypes, strict=False)
        )
        minor_allele = {
            "ev.qc.minor_allele": dict(decisions=self.contributing, inside_tie=self.tied, wide=0, boundary=0)
        }
        return histogram, cells, minor_allele


# ---------------------------------------------------------------------------------------------
# The per-library fit
# ---------------------------------------------------------------------------------------------


@kernel(overloads="f64*3", cache=True, nogil=True)
def _log_binomial(k, d, p):
    """log of p^k (1 - p)^(d - k) (the binomial coefficient is common to every component)."""
    return k * math.log(p) + (d - k) * math.log1p(-p)


@kernel(overloads="f64*4", cache=True, nogil=True)
def _log_beta_binomial(k, d, h, rho):
    """Beta-binomial (mean h, latent dispersion rho) without the binomial coefficient; rho = 0 is Bin(d, h)."""
    if rho == 0.0:
        return _log_binomial(k, d, h)
    concentration = 1.0 / rho - 1.0
    a, b = h * concentration, (1.0 - h) * concentration
    return (
        math.lgamma(k + a)
        - math.lgamma(a)
        + math.lgamma(d - k + b)
        - math.lgamma(b)
        + math.lgamma(concentration)
        - math.lgamma(d + concentration)
    )


@kernel(overloads="f64, f64", cache=True, nogil=True)
def _log_artefact(k, d):
    """A local artefact's minor fraction, uniform on [0, 1], without the binomial coefficient: B(k + 1, d - k + 1)
    (with it, k is uniform on 0..d)."""
    return math.lgamma(k + 1.0) + math.lgamma(d - k + 1.0) - math.lgamma(d + 2.0)


@kernel(overloads="f64[2], f64[1], f64[1], i64[1], i64, i64, lit(False)|lit(True)|b, f64[1]", cache=True, nogil=True)
def _objective(F, FA, n, cls, Q, contamination, with_c, y):
    value = 0.0
    for b in range(len(n)):
        if n[b] == 0.0:
            continue
        m = 0.0
        base = cls[b] * Q
        for p in range(Q):
            m += y[base + p] * F[p, b]
        if with_c:
            m += y[contamination] * FA[b]
        value += n[b] * math.log(max(m, POSITIVE_WEIGHT_FLOOR))
    return value


@kernel(overloads="f64[2], i64, f64[1], f64[1], b, f64[2], f64[1], f64[1]", cache=True, nogil=True)
def _cholesky_factor_solve2(A, size, rhs1, rhs2, solve2, factor, out1, out2):
    """Factor the leading size x size SPD block of A once (Cholesky) and solve for out1 (and out2 if solve2)."""
    for i in range(size):
        for j in range(i + 1):
            total = A[i, j]
            for q in range(j):
                total -= factor[i, q] * factor[j, q]
            if i == j:
                if not total > 0.0:
                    return False
                factor[i, i] = math.sqrt(total)
            else:
                factor[i, j] = total / factor[j, j]
    for i in range(size):
        total = rhs1[i]
        for q in range(i):
            total -= factor[i, q] * out1[q]
        out1[i] = total / factor[i, i]
    for i in range(size - 1, -1, -1):
        total = out1[i]
        for q in range(i + 1, size):
            total -= factor[q, i] * out1[q]
        out1[i] = total / factor[i, i]
    if solve2:
        for i in range(size):
            total = rhs2[i]
            for q in range(i):
                total -= factor[i, q] * out2[q]
            out2[i] = total / factor[i, i]
        for i in range(size - 1, -1, -1):
            total = out2[i]
            for q in range(i + 1, size):
                total -= factor[q, i] * out2[q]
            out2[i] = total / factor[i, i]
    return True


@kernel(
    overloads=(
        "f64[2], f64[1], f64[1], i64[1], i64, lit(False)|lit(True)|b, f64[1], lit(4)",
        "f64[2], f64[1], f64[1], i64[1], i64, b, f64[1], i64",
    ),
    cache=True, nogil=True,
)
def _weights(F, FA, n, cls, classes, with_c, y, iterations):
    """Maximise sum_b n_b log(sum_p y[cls_b Q + p] F[p, b] + y[classes Q] FA_b) over the mixture weights: y >= 0,
    and in every class the Q component weights plus the contamination share (common to all classes) sum to 1.
    y holds a feasible start and returns the improved weights; at most ``iterations`` Newton iterations.

    Projected, damped Newton on the concave objective using the exact block-diagonal arrowhead structure of the
    Hessian (J independent P x P blocks coupled only through the single contamination scalar c via 1D Schur
    complement), reducing the Cholesky solve from O((J P)^3) to O(J P^3)."""
    Q = F.shape[0]
    P = Q - 1
    contamination = classes * Q
    pivot = np.empty(classes, np.int64)
    g_blk = np.zeros((classes, P))
    h_blk = np.zeros((classes, P, P))
    h_c = np.zeros((classes, P))
    direction = np.empty(P + 1)
    trial = np.empty(len(y))
    density = np.empty(len(n))
    free_idx = np.empty((classes, P), np.int64)
    free_cnt = np.empty(classes, np.int64)
    A = np.empty((P, P))
    factor = np.empty((P, P))
    rhs = np.empty(P)
    rhs_c = np.empty(P)
    sol_g = np.empty((classes, P))
    sol_c = np.empty((classes, P))
    value = _objective(F, FA, n, cls, Q, contamination, with_c, y)
    damping = WEIGHT_DAMPING_FLOOR
    for _ in range(iterations):
        for j in range(classes):
            best = 0
            for p in range(1, Q):
                if y[j * Q + p] > y[j * Q + best]:
                    best = p
            pivot[j] = best
        g_blk[:, :] = 0.0
        h_blk[:, :, :] = 0.0
        h_c[:, :] = 0.0
        g_c = 0.0
        h_cc = 0.0
        smallest = np.inf
        for b in range(len(n)):
            if n[b] == 0.0:
                continue
            base = cls[b] * Q
            m = 0.0
            for p in range(Q):
                m += y[base + p] * F[p, b]
            if with_c:
                m += y[contamination] * FA[b]
            m = max(m, POSITIVE_WEIGHT_FLOOR)
            density[b] = m
            smallest = min(smallest, m)
        scale = smallest if smallest * smallest < POSITIVE_WEIGHT_FLOOR else 1.0
        for b in range(len(n)):
            if n[b] == 0.0:
                continue
            j = cls[b]
            m = density[b] / scale
            weight = n[b] / (m * m)
            f0 = F[pivot[j], b]
            for p in range(P):
                q = p if p < pivot[j] else p + 1
                direction[p] = F[q, b] - f0
            if with_c:
                direction[P] = FA[b] - f0
            nb_over_m = n[b] / m
            for p in range(P):
                dp = direction[p]
                g_blk[j, p] += nb_over_m * dp
                wdp = weight * dp
                for u in range(p + 1):
                    h_blk[j, p, u] += wdp * direction[u]
                if with_c:
                    h_c[j, p] += wdp * direction[P]
            if with_c:
                g_c += nb_over_m * direction[P]
                h_cc += weight * direction[P] * direction[P]
        total_free = 0
        largest = 0.0
        for j in range(classes):
            cnt = 0
            for p in range(P):
                q = p if p < pivot[j] else p + 1
                if not (y[j * Q + q] <= 0.0 and g_blk[j, p] <= 0.0):
                    free_idx[j, cnt] = p
                    cnt += 1
                    if h_blk[j, p, p] > largest:
                        largest = h_blk[j, p, p]
            free_cnt[j] = cnt
            total_free += cnt
        c_free = with_c and not (y[contamination] <= 0.0 and g_c <= 0.0)
        if c_free:
            total_free += 1
            if h_cc > largest:
                largest = h_cc
        if total_free == 0 or not largest > 0.0:
            break
        accepted = False
        new_value = value
        while damping <= WEIGHT_DAMPING_CEILING:
            ok = True
            schur = (h_cc + damping * largest) if c_free else 1.0
            schur_rhs = g_c if c_free else 0.0
            for j in range(classes):
                cnt = free_cnt[j]
                if cnt == 0:
                    continue
                for a in range(cnt):
                    pa = free_idx[j, a]
                    rhs[a] = g_blk[j, pa]
                    if c_free:
                        rhs_c[a] = h_c[j, pa]
                    for b_i in range(a):
                        pb_i = free_idx[j, b_i]
                        v = h_blk[j, pa, pb_i] if pa >= pb_i else h_blk[j, pb_i, pa]
                        A[a, b_i] = v
                        A[b_i, a] = v
                    A[a, a] = h_blk[j, pa, pa] + damping * largest
                if not _cholesky_factor_solve2(A, cnt, rhs, rhs_c, c_free, factor, sol_g[j], sol_c[j]):
                    ok = False
                    break
                if c_free:
                    for a in range(cnt):
                        schur -= rhs_c[a] * sol_c[j, a]
                        schur_rhs -= rhs_c[a] * sol_g[j, a]
            if ok and (not c_free or schur > 0.0):
                dc = (schur_rhs / schur) if c_free else 0.0
                for i in range(len(y)):
                    trial[i] = y[i]
                if c_free:
                    trial[contamination] = max(y[contamination] + scale * dc, 0.0)
                for j in range(classes):
                    cnt = free_cnt[j]
                    for a in range(cnt):
                        p = free_idx[j, a]
                        q = j * Q + (p if p < pivot[j] else p + 1)
                        step_q = sol_g[j, a] - (sol_c[j, a] * dc if c_free else 0.0)
                        trial[q] = max(y[q] + scale * step_q, 0.0)
                feasible = True
                share = trial[contamination] if with_c else 0.0
                for j in range(classes):
                    rest = share
                    for p in range(Q):
                        if p != pivot[j]:
                            rest += trial[j * Q + p]
                    trial[j * Q + pivot[j]] = 1.0 - rest
                    if not rest <= 1.0:
                        feasible = False
                if feasible:
                    new_value = _objective(F, FA, n, cls, Q, contamination, with_c, trial)
                    if new_value >= value:
                        accepted = True
                        break
            damping *= WEIGHT_DAMPING_GROWTH
        if not accepted:
            break
        damping = max(damping * WEIGHT_DAMPING_SHRINK, WEIGHT_DAMPING_FLOOR)
        for i in range(len(y)):
            y[i] = trial[i]
        change = new_value - value
        value = new_value
        if change <= WEIGHT_GAIN_TOLERANCE * max(1.0, abs(value)):
            break
    return value


@kernel(overloads="f64[1], i64, i64, f64", cache=True, nogil=True)
def _feasible(y, classes, Q, share):
    """Scale each class's component weights so that they and the contamination share sum to 1."""
    for j in range(classes):
        total = 0.0
        for p in range(Q):
            total += y[j * Q + p]
        if total > 0.0:
            scale = (1.0 - share) / total
            for p in range(Q):
                y[j * Q + p] *= scale
        else:
            fill = (1.0 - share) / Q
            for p in range(Q):
                y[j * Q + p] = fill


@kernel(overloads="f64[1], f64[1], i64[1], f64[1], i64, i64", cache=True, nogil=True)
def _region_share(x, A, pb, pw, start, stop):
    """The artefact share pi in [0, 1) maximising sum_e w_e log((1 - pi) x_b + pi A_b) over a region's cells (concave
    in pi): 0 when the slope at 0 is not positive, else safeguarded 1D Newton on the monotone derivative."""
    slope0 = 0.0
    for e in range(start, stop):
        b = pb[e]
        slope0 += pw[e] * (A[b] - x[b]) / x[b]
    if slope0 <= 0.0:
        return 0.0
    lo = _SHARE_FLOOR
    hi = 1.0 - REGION_SHARE_CEILING_GAP
    slope_hi = 0.0
    for e in range(start, stop):
        b = pb[e]
        diff = A[b] - x[b]
        slope_hi += pw[e] * diff / ((1.0 - hi) * x[b] + hi * A[b])
    if slope_hi >= 0.0:
        return hi
    slope_lo = 0.0
    for e in range(start, stop):
        b = pb[e]
        diff = A[b] - x[b]
        slope_lo += pw[e] * diff / ((1.0 - lo) * x[b] + lo * A[b])
    if slope_lo <= 0.0:
        return lo
    pi = 0.05 if 0.05 < hi else 0.5 * (lo + hi)
    for _ in range(32):
        g = 0.0
        h = 0.0
        for e in range(start, stop):
            b = pb[e]
            diff = A[b] - x[b]
            denom = (1.0 - pi) * x[b] + pi * A[b]
            r = diff / denom
            g += pw[e] * r
            h += pw[e] * r * r
        if g > 0.0:
            lo = pi
        else:
            hi = pi
        if hi - lo <= 1e-14 * max(_SHARE_FLOOR, pi):
            return 0.5 * (lo + hi)
        cand = (pi + g / h) if h > 0.0 else 0.5 * (lo + hi)
        if not (lo < cand < hi):
            cand = math.sqrt(lo * hi) if hi > 10.0 * lo else 0.5 * (lo + hi)
        if abs(cand - pi) <= 1e-14 * max(_SHARE_FLOOR, pi):
            return cand
        pi = cand
    return 0.5 * (lo + hi)


@kernel(
    overloads="f64[2], f64[1], f64[1], i64[1], i64, lit(False)|lit(True)|b, f64[1], i64[1], i64[1], f64[1]*4",
    cache=True, nogil=True,
)
def _artefact_em(F, FA, A, cls, classes, with_c, y, region_start, pb, pw, nbar, x, share):
    """Maximise sum_R max_{pi_R} sum_{b in R} w_b log((1 - pi_R) x_b + pi_R A_b) over the mixture weights y (and c
    when with_c) by generalised EM: each E-step sets every region's pi_R to its maximum given x and gives each bin its
    posterior weight of being an ordinary (non-artefact) cell; the M-step takes damped Newton steps on the concave
    weighted mixture problem. The objective never decreases. Returns it at the final weights; share holds pi_R."""
    B = F.shape[1]
    Q = F.shape[0]
    contamination = classes * Q
    R = len(region_start) - 1
    previous = -np.inf
    total = -np.inf
    for iteration in range(_EM_ITERATIONS + 1):
        for b in range(B):
            m = 0.0
            base = cls[b] * Q
            for p in range(Q):
                m += y[base + p] * F[p, b]
            if with_c:
                m += y[contamination] * FA[b]
            x[b] = max(m, POSITIVE_WEIGHT_FLOOR)
            nbar[b] = 0.0
        total = 0.0
        for r in range(R):
            start, stop = region_start[r], region_start[r + 1]
            pi = _region_share(x, A, pb, pw, start, stop) if stop > start else 0.0
            share[r] = pi
            for e in range(start, stop):
                b = pb[e]
                mixed = (1.0 - pi) * x[b] + pi * A[b]
                total += pw[e] * math.log(mixed)
                nbar[b] += pw[e] * (1.0 - pi) * x[b] / mixed
        if iteration == _EM_ITERATIONS or total - previous <= _EM_TOLERANCE * max(1.0, abs(total)):
            break
        previous = total
        _weights(F, FA, nbar, cls, classes, with_c, y, _M_STEP_ITERATIONS)
    return total


@kernel(
    overloads=(
        "i64[1], i64[1], f64[1], f64[1], i64[1], i64[1], i64[2], i64[1], i64[1],"
        " f64[1], f64[1], f64[2], f64[1], f64[1], f64[2]*3, f64[1], f64[1], f64[2]"
    ),
    cache=True, nogil=True, parallel=True,
)
def _profiles(
    bin_start,
    orientation,
    depth,
    minor,
    cls,
    classes,
    region_start_all,
    pair_start,
    pb_all,
    pw_all,
    errors,
    balances,
    fractions,
    null_out,
    alt_out,
    share_out,
    mix_out,
    artefact_out,
    peak_out,
    region_share_out,
):
    """Per library (a range of distinct (orientation, depth, minor reads) bins, and its region-bin pairs): the null
    maximum, and per foreign fraction the alternative maximum and its contamination share, with the artefact
    components; mix_out holds the null's component weights (class-major; error rates, then own heterozygotes), and region_share_out holds the null's shares.
    Each fraction's alternative is the better of two fits: warm-started from the previous fraction's, and started
    afresh from the null's weights. The unsupported artefact-free branch is omitted."""
    G = len(fractions)
    E = len(errors)
    V = len(balances)
    Q = E + V
    for lib in prange(len(bin_start) - 1):
        lo, hi = bin_start[lib], bin_start[lib + 1]
        B = hi - lo
        null_out[lib] = np.nan
        mix_out[lib, :] = np.nan
        artefact_out[lib] = np.nan
        peak_out[lib] = np.nan
        region_share_out[lib, :] = np.nan
        for g in range(G):
            alt_out[lib, g] = np.nan
            share_out[lib, g] = np.nan
        if B == 0:
            continue
        J = classes[lib]
        o, d, k = orientation[lo:hi], depth[lo:hi], minor[lo:hi]
        c = cls[lo:hi]
        p0, p1 = pair_start[lib], pair_start[lib + 1]
        pb = pb_all[p0:p1]
        pw = pw_all[p0:p1]
        region_start = region_start_all[lib]
        # Per-bin scale: the largest component log likelihood over every grid; it cancels in every comparison.
        logs = np.empty((Q, B))
        scale = np.empty(B)
        artefact = np.empty(B)
        for b in range(B):
            artefact[b] = _log_artefact(k[b], d[b])
            s = artefact[b]
            for u in range(E):
                logs[u, b] = _log_binomial(k[b], d[b], errors[u])
                s = max(s, logs[u, b])
            for v in range(V):
                h = balances[v, 0]
                logs[E + v, b] = _log_beta_binomial(k[b], d[b], h if o[b] == 1 else 1.0 - h, balances[v, 1])
                s = max(s, logs[E + v, b])
            for a in fractions:
                s = max(s, _log_binomial(k[b], d[b], a))
            scale[b] = s
        F = np.empty((Q, B))
        FA = np.zeros(B)
        A = np.empty(B)
        for b in range(B):
            A[b] = math.exp(artefact[b] - scale[b])
            for p in range(Q):
                F[p, b] = math.exp(logs[p, b] - scale[b])
        nbar = np.empty(B)
        x = np.empty(B)
        R = len(region_start) - 1
        share = np.empty(R)
        y = np.empty(J * Q + 1)
        start = np.empty(J * Q + 1)
        # With the artefact components.
        for j in range(J):
            for u in range(E):
                y[j * Q + u] = (1.0 - _WEIGHT_START) / E
            for v in range(V):
                y[j * Q + E + v] = _WEIGHT_START / V
        y[J * Q] = 0.0
        for b in range(B):
            FA[b] = 0.0
        null_out[lib] = _artefact_em(F, FA, A, c, J, False, y, region_start, pb, pw, nbar, x, share)
        for i in range(J * Q):
            mix_out[lib, i] = y[i]
        peak = 0.0
        for r in range(R):
            peak = max(peak, share[r])
        peak_out[lib] = peak
        region_share_out[lib, :] = share
        kept = 0.0
        weight = 0.0
        for e in range(len(pw)):
            weight += pw[e]
        for b in range(B):
            kept += nbar[b]
        artefact_out[lib] = 1.0 - kept / weight if weight > 0.0 else np.nan
        y[J * Q] = _WEIGHT_START
        _feasible(y, J, Q, y[J * Q])
        # Every fraction is also fitted from the null's weights with the starting share (the first fraction's start),
        # and the better fit continues the chain. The M-step's pivot is the largest class weight, which cannot leave
        # the all-foreign vertex (class weights near zero, c near one) once the warm-started chain reaches it, so the
        # chain alone can stop below the fraction's maximum (C02).
        origin = y.copy()
        restart = np.empty(J * Q + 1)
        best = -np.inf
        for g in range(G):
            for b in range(B):
                FA[b] = math.exp(_log_binomial(k[b], d[b], fractions[g]) - scale[b])
            if y[J * Q] < _WEIGHT_START:
                y[J * Q] = _WEIGHT_START
                _feasible(y, J, Q, y[J * Q])
            value = _artefact_em(F, FA, A, c, J, True, y, region_start, pb, pw, nbar, x, share)
            if g > 0:
                restart[:] = origin
                again = _artefact_em(F, FA, A, c, J, True, restart, region_start, pb, pw, nbar, x, share)
                if again > value:
                    value = again
                    y[:] = restart
            alt_out[lib, g] = value
            share_out[lib, g] = y[J * Q]
            if alt_out[lib, g] > best:
                best = alt_out[lib, g]
                start[:] = y
        # The null is the alternative with no contamination share: polish it from the best alternative's weights
        # too, reducing the risk that incomplete null optimisation appears as evidence.
        start[J * Q] = 0.0
        _feasible(start, J, Q, 0.0)
        for b in range(B):
            FA[b] = 0.0
        polished = _artefact_em(F, FA, A, c, J, False, start, region_start, pb, pw, nbar, x, share)
        if polished > null_out[lib]:
            null_out[lib] = polished
            for i in range(J * Q):
                mix_out[lib, i] = start[i]
            peak = 0.0
            for r in range(R):
                peak = max(peak, share[r])
            peak_out[lib] = peak
            region_share_out[lib, :] = share
            kept = 0.0
            for b in range(B):
                kept += nbar[b]
            artefact_out[lib] = 1.0 - kept / weight if weight > 0.0 else np.nan


def _power_noncentrality(threshold):
    """Noncentrality whose chi-square survival at the working threshold reaches report power."""
    if ncx2.sf(threshold, 1, 0.0) >= SAMPLE_DETECTION_POWER:
        return 0.0
    upper = max(threshold, 1.0)
    while ncx2.sf(threshold, 1, upper) < SAMPLE_DETECTION_POWER:
        upper *= 2.0
    return brentq(lambda nc: ncx2.sf(threshold, 1, nc) - SAMPLE_DETECTION_POWER, 0.0, upper)


@kernel(overloads="f64, f64", cache=True, nogil=True)
def _relative_entropy_term(alternative, log_null):
    """One nonnegative term of KL, including the linear terms that cancel over the support."""
    null = math.exp(log_null)
    if alternative == 0.0:
        return null
    return alternative * (math.log(alternative) - log_null) - alternative + null


@kernel(overloads="f64[2], f64*3", cache=True, nogil=True)
def _asimov_bound(law, share, lower, upper):
    """Exact weighted 2 KL at a point, or an upper bound over an amplitude interval.

    For each k, Bin(k; d, a) has its minimum at an endpoint and its maximum at k/d or an endpoint.
    The alternative probability is affine in that binomial PMF, and each relative entropy term is convex
    in the alternative probability. Summing the per-k maxima bounds every amplitude in the interval.
    """
    total = 0.0
    for b in range(len(law)):
        depth, minor, log_choose, mode_probability, ordinary, artefact, log_null, ordinary_share, weight = law[b]
        base = (1.0 - share) * ordinary + artefact
        foreign = share * ordinary_share
        left = math.exp(log_choose + _log_binomial(minor, depth, lower))
        term = _relative_entropy_term(base + foreign * left, log_null)
        if upper > lower:
            right = math.exp(log_choose + _log_binomial(minor, depth, upper))
            term = max(term, _relative_entropy_term(base + foreign * right, log_null))
            if lower < minor / depth < upper:
                term = max(term, _relative_entropy_term(base + foreign * mode_probability, log_null))
        total += weight * term
    return 2.0 * total


# Report-only branch-and-bound DFS node budget in _detection_amplitude (nodes); caps worst-case
# work when the convex interval bound stays above target over a wide sub-target plateau (L-CHR-11).
_DETECTION_NODE_LIMIT = 100_000


@kernel(overloads="f64[2], f64*4", cache=True, nogil=True)
def _detection_amplitude(law, share, minimum, ceiling, target):
    """Find the first crossing by left-first bisection, pruning intervals with proven sub-target bounds."""
    if _asimov_bound(law, share, minimum, minimum) >= target:
        return minimum, False
    if share == 0.0:
        return ceiling, True

    # A mixture null need not give monotone power. Search the lower half first, even if both endpoints
    # fall below target. Stop at the amplitude resolution, returning the passing edge of the first bracket,
    # or return the conservative ceiling (capped=True) if the report-only DFS node budget is exhausted.
    tolerance = SAMPLE_DETECTION_AMPLITUDE_TOLERANCE
    levels = 2 + int(math.ceil(math.log2(max(1.0, (ceiling - minimum) / tolerance))))
    pending = np.empty((levels, 2))
    pending[0, 0], pending[0, 1] = minimum, ceiling
    size = 1
    nodes = 0
    while size and nodes < _DETECTION_NODE_LIMIT:
        nodes += 1
        size -= 1
        lower, upper = pending[size]
        if upper - lower <= tolerance:
            if _asimov_bound(law, share, upper, upper) >= target:
                return upper, False
        elif _asimov_bound(law, share, lower, upper) >= target:
            middle = (lower + upper) * 0.5
            pending[size, 0], pending[size, 1] = middle, upper
            pending[size + 1, 0], pending[size + 1, 1] = lower, middle
            size += 2
    return ceiling, True


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _rel_ent_fast(alternative, log_null, null):
    """Exact nonnegative KL term using precomputed ``null = exp(log_null)``."""
    if alternative == 0.0:
        return null
    return alternative * (math.log(alternative) - log_null) - alternative + null


@kernel(overloads=(), cache=True, nogil=True, inline="always")
def _fill_binom_active(d, a, lg_tbl, out):
    """Fill active range [k_lo, k_hi] of Bin(k; d, a) via multiplicative recurrence around mode int(d*a).
    Entries outside [k_lo, k_hi] are guaranteed <= 1e-30 (contribution to KL < 1e-19)."""
    if a <= 0.0:
        out[0] = 1.0
        return np.int64(0), np.int64(0)
    if a >= 1.0:
        out[d] = 1.0
        return np.int64(d), np.int64(d)
    k0 = np.int64(int(float(d) * a))
    if k0 < 0:
        k0 = np.int64(0)
    elif k0 > d:
        k0 = np.int64(d)
    lgd = lg_tbl[d]
    p0 = math.exp(lgd - lg_tbl[k0] - lg_tbl[d - k0] + (0.0 if k0 == 0 else k0 * math.log(a)) + (0.0 if k0 == d else (d - k0) * math.log1p(-a)))
    out[k0] = p0
    cut = 1e-30
    ratio_up = a / (1.0 - a)
    ratio_dn = (1.0 - a) / a
    k_lo = k0
    p = p0
    k = k0
    while k > 0:
        p = p * (float(k) / float(d - k + 1)) * ratio_dn
        k -= 1
        if p < cut:
            break
        out[k] = p
        k_lo = k
    k_hi = k0
    p = p0
    k = k0
    while k < d:
        p = p * (float(d - k) / float(k + 1)) * ratio_up
        k += 1
        if p < cut:
            break
        out[k] = p
        k_hi = k
    return k_lo, k_hi


@kernel(overloads="i64[1]*3, f64[1]*7, f64, f64[1]*3, f64*2", cache=True, nogil=True)
def _asimov_bound_grouped(
    u_depths, d_k_off, dk_row_off, mode_probs,
    row_base, row_foreign, row_log_null, row_null, row_weight, row_base_term,
    base_total, lg_tbl, p_lo_buf, p_hi_buf, lower, upper,
):
    """Exact grouped equivalent of _asimov_bound: evaluates Bin(k; d, a) once per distinct (d, k)
    via multiplicative recurrence and visits only active k where Bin(k; d, [lower, upper]) > 1e-30."""
    delta = 0.0
    n_depths = len(u_depths)
    is_interval = upper > lower
    for di in range(n_depths):
        d = u_depths[di]
        k_base = d_k_off[di]
        lo1, hi1 = _fill_binom_active(d, lower, lg_tbl, p_lo_buf)
        if not is_interval:
            for k in range(lo1, hi1 + 1):
                p = p_lo_buf[k]
                dk_idx = k_base + k
                r0 = dk_row_off[dk_idx]
                r1 = dk_row_off[dk_idx + 1]
                for row in range(r0, r1):
                    t = _rel_ent_fast(row_base[row] + row_foreign[row] * p, row_log_null[row], row_null[row])
                    delta += row_weight[row] * (t - row_base_term[row])
            continue
        lo2, hi2 = _fill_binom_active(d, upper, lg_tbl, p_hi_buf)
        k_in_lo = np.int64(math.floor(float(d) * lower)) + 1
        k_in_hi = np.int64(math.ceil(float(d) * upper)) - 1
        k_start = lo1 if lo1 < lo2 else lo2
        k_end = hi1 if hi1 > hi2 else hi2
        if k_in_lo <= k_in_hi:
            if k_in_lo < k_start:
                k_start = k_in_lo
            if k_in_hi > k_end:
                k_end = k_in_hi
        if k_start < 0:
            k_start = np.int64(0)
        if k_end > d:
            k_end = d
        for k in range(k_start, k_end + 1):
            pl = p_lo_buf[k] if (lo1 <= k <= hi1) else 0.0
            pr = p_hi_buf[k] if (lo2 <= k <= hi2) else 0.0
            in_mid = d > 0 and lower < float(k) / float(d) < upper
            dk_idx = k_base + k
            pm = mode_probs[dk_idx] if in_mid else 0.0
            r0 = dk_row_off[dk_idx]
            r1 = dk_row_off[dk_idx + 1]
            # Convexity of KL(base + foreign * p || null): max over {pl, pr, pm} is attained at min(pl, pr) or max(pl, pr, pm).
            p_min = pl if pl <= pr else pr
            p_max = pr if pr >= pl else pl
            if in_mid and pm > p_max:
                p_max = pm
            for row in range(r0, r1):
                rb = row_base[row]
                rf = row_foreign[row]
                rln = row_log_null[row]
                rn = row_null[row]
                rbt = row_base_term[row]
                t_lo = rbt if p_min == 0.0 else _rel_ent_fast(rb + rf * p_min, rln, rn)
                t_hi = t_lo if p_max == p_min else _rel_ent_fast(rb + rf * p_max, rln, rn)
                term = t_hi if t_hi > t_lo else t_lo
                delta += row_weight[row] * (term - rbt)
    return 2.0 * (base_total + delta)


@kernel(overloads="i64[1]*3, f64[1]*8, f64*4", cache=True, nogil=True)
def _detection_amplitude_grouped(
    u_depths, d_k_off, dk_row_off, mode_probs,
    row_ord, row_art, row_log_null, row_null, row_oshare, row_weight,
    lg_tbl, share, minimum, ceiling, target,
):
    """Exact grouped equivalent of _detection_amplitude: precomputes per-row baseline KL once per share."""
    n_rows = len(row_ord)
    max_d = int(u_depths[len(u_depths) - 1]) if len(u_depths) > 0 else 0
    row_base = np.empty(n_rows, np.float64)
    row_foreign = np.empty(n_rows, np.float64)
    row_base_term = np.empty(n_rows, np.float64)
    one_minus_s = 1.0 - share
    base_total = 0.0
    for row in range(n_rows):
        rb = one_minus_s * row_ord[row] + row_art[row]
        rf = share * row_oshare[row]
        bt = _rel_ent_fast(rb, row_log_null[row], row_null[row])
        row_base[row] = rb
        row_foreign[row] = rf
        row_base_term[row] = bt
        base_total += row_weight[row] * bt
    p_lo_buf = np.empty(max_d + 1, np.float64)
    p_hi_buf = np.empty(max_d + 1, np.float64)

    if _asimov_bound_grouped(
        u_depths, d_k_off, dk_row_off, mode_probs,
        row_base, row_foreign, row_log_null, row_null, row_weight, row_base_term,
        base_total, lg_tbl, p_lo_buf, p_hi_buf, minimum, minimum,
    ) >= target:
        return minimum, False
    if share == 0.0:
        return ceiling, True

    tolerance = SAMPLE_DETECTION_AMPLITUDE_TOLERANCE
    levels = 2 + int(math.ceil(math.log2(max(1.0, (ceiling - minimum) / tolerance))))
    pending = np.empty((levels, 2))
    pending[0, 0], pending[0, 1] = minimum, ceiling
    size = 1
    nodes = 0
    while size and nodes < _DETECTION_NODE_LIMIT:
        nodes += 1
        size -= 1
        lower, upper = pending[size]
        if upper - lower <= tolerance:
            if _asimov_bound_grouped(
                u_depths, d_k_off, dk_row_off, mode_probs,
                row_base, row_foreign, row_log_null, row_null, row_weight, row_base_term,
                base_total, lg_tbl, p_lo_buf, p_hi_buf, upper, upper,
            ) >= target:
                return upper, False
        elif _asimov_bound_grouped(
            u_depths, d_k_off, dk_row_off, mode_probs,
            row_base, row_foreign, row_log_null, row_null, row_weight, row_base_term,
            base_total, lg_tbl, p_lo_buf, p_hi_buf, lower, upper,
        ) >= target:
            middle = (lower + upper) * 0.5
            pending[size, 0], pending[size, 1] = middle, upper
            pending[size + 1, 0], pending[size + 1, 1] = lower, middle
            size += 2
    return ceiling, True


@kernel(
    overloads="i64[1], i64[1], f64[1], i64[1], i64[2], i64[1], i64[1], f64[1], f64[1], f64[2]*3, f64*4",
    cache=True, nogil=True, parallel=True,
)
def _detection_limits(
    offsets, orientation, depth, labels, region_start, pair_offsets, pair_bin, pair_weight,
    errors, balances, mix, region_share, minimum, ceiling, population_share, target,
):
    """Parallel over libraries. Build the full minor-count laws grouped by distinct (depth, minor) so
    binomial evaluations are shared across orientations and regions and active-k recurrences skip zero tails."""
    n_lib = len(offsets) - 1
    limits = np.full((n_lib, 2), np.nan)
    capped = np.zeros((n_lib, 2), np.bool_)
    for lib in prange(n_lib):
        lo, hi = offsets[lib], offsets[lib + 1]
        if lo == hi:
            continue

        # Bins from _fit are sorted by orientation, depth and observed minor count.
        group_of_bin = np.empty(hi - lo, np.int64)
        first_bin = np.empty(hi - lo, np.int64)
        groups = 0
        max_d = np.int64(0)
        for b in range(lo, hi):
            if b == lo or orientation[b] != orientation[b - 1] or depth[b] != depth[b - 1]:
                first_bin[groups] = b
                d_b = np.int64(depth[b])
                if d_b > max_d:
                    max_d = d_b
                groups += 1
            group_of_bin[b - lo] = groups - 1
        starts = region_start[lib]
        n_regions = len(starts) - 1
        pi_vals = region_share[lib, :n_regions]
        pi_order = np.argsort(pi_vals, kind="mergesort")
        unique_pi = np.empty(n_regions, np.float64)
        region_bucket = np.empty(n_regions, np.int64)
        n_pi = 0
        for idx in range(n_regions):
            r = pi_order[idx]
            pi = pi_vals[r]
            if n_pi == 0 or pi != unique_pi[n_pi - 1]:
                unique_pi[n_pi] = pi
                n_pi += 1
            region_bucket[r] = n_pi - 1
        weights = np.zeros((groups, n_pi))
        pair_start = pair_offsets[lib]
        for r in range(n_regions):
            bucket = region_bucket[r]
            for entry in range(pair_start + starts[r], pair_start + starts[r + 1]):
                weights[group_of_bin[pair_bin[entry]], bucket] += pair_weight[entry]

        # Group by unique depths across both orientations (at most 2 groups per depth).
        g_depths = np.empty(groups, np.int64)
        for g in range(groups):
            g_depths[g] = np.int64(depth[first_bin[g]])
        g_order = np.argsort(g_depths, kind="mergesort")
        u_depths = np.empty(groups, np.int64)
        dg_start = np.empty(groups + 1, np.int64)
        n_ud = 0
        for idx in range(groups):
            d_val = g_depths[g_order[idx]]
            if n_ud == 0 or d_val != u_depths[n_ud - 1]:
                u_depths[n_ud] = d_val
                dg_start[n_ud] = idx
                n_ud += 1
        dg_start[n_ud] = groups
        u_depths = u_depths[:n_ud]

        lg_tbl = np.empty(max_d + 1, np.float64)
        lg_tbl[0] = 0.0
        for j in range(1, max_d + 1):
            lg_tbl[j] = lg_tbl[j - 1] + math.log(float(j))

        # Precompute (d, k) index layout and total active law rows.
        d_k_off = np.empty(n_ud + 1, np.int64)
        d_k_off[0] = 0
        n_rows = np.int64(0)
        for di in range(n_ud):
            d_val = u_depths[di]
            d_k_off[di + 1] = d_k_off[di] + d_val + 1
            nz_for_d = np.int64(0)
            for idx in range(dg_start[di], dg_start[di + 1]):
                nz_for_d += np.count_nonzero(weights[g_order[idx]])
            n_rows += (d_val + 1) * nz_for_d

        n_dk = d_k_off[n_ud]
        dk_row_off = np.empty(n_dk + 1, np.int64)
        mode_probs = np.empty(n_dk, np.float64)
        row_ord = np.empty(n_rows, np.float64)
        row_art = np.empty(n_rows, np.float64)
        row_log_null = np.empty(n_rows, np.float64)
        row_null = np.empty(n_rows, np.float64)
        row_oshare = np.empty(n_rows, np.float64)
        row_weight = np.empty(n_rows, np.float64)

        n_errors = len(errors)
        n_components = n_errors + len(balances)
        # Precompute log(mix) and active component indices per depth class for this library.
        log_errors = np.empty(n_errors, np.float64)
        log1m_errors = np.empty(n_errors, np.float64)
        for j in range(n_errors):
            log_errors[j] = math.log(errors[j]) if errors[j] > 0.0 else -np.inf
            log1m_errors[j] = math.log1p(-errors[j]) if errors[j] < 1.0 else -np.inf

        row = np.int64(0)
        dk_idx = np.int64(0)
        for di in range(n_ud):
            d_i = u_depths[di]
            d = float(d_i)
            lgd = lg_tbl[d_i]
            g_lo = dg_start[di]
            g_hi = dg_start[di + 1]
            # Collect active (group, r) pairs for this depth once.
            n_g = g_hi - g_lo
            # Precompute log_ordinary[g_local, k] for the 1 or 2 orientations at depth d_i.
            log_ord_buf = np.empty((n_g, d_i + 1), np.float64)
            for gi in range(n_g):
                g = g_order[g_lo + gi]
                b = first_bin[g]
                ori_b = orientation[b]
                base = labels[b] * n_components
                # Pre-collect active components for this depth class.
                for count in range(d_i + 1):
                    k = float(count)
                    log_choose = lgd - lg_tbl[count] - lg_tbl[d_i - count]
                    log_ordinary = -np.inf
                    for j in range(n_components):
                        mass = mix[lib, base + j]
                        if mass <= 0.0:
                            continue
                        if j < n_errors:
                            log_component = (0.0 if count == 0 else k * log_errors[j]) + (
                                0.0 if count == d_i else (d - k) * log1m_errors[j]
                            )
                        else:
                            h, rho = balances[j - n_errors]
                            log_component = _log_beta_binomial(k, d, h if ori_b else 1.0 - h, rho)
                        log_ordinary = np.logaddexp(log_ordinary, math.log(mass) + log_component)
                    log_ord_buf[gi, count] = log_ordinary + log_choose

            for count in range(d_i + 1):
                dk_row_off[dk_idx] = row
                k = float(count)
                log_choose = lgd - lg_tbl[count] - lg_tbl[d_i - count]
                if 0 < count < d_i:
                    p_m = k / d
                    mode_probs[dk_idx] = math.exp(log_choose + k * math.log(p_m) + (d - k) * math.log1p(-p_m))
                else:
                    mode_probs[dk_idx] = 1.0
                for gi in range(n_g):
                    g = g_order[g_lo + gi]
                    log_ordinary = log_ord_buf[gi, count]
                    for r in range(n_pi):
                        wt = weights[g, r]
                        if wt == 0.0:
                            continue
                        pi = unique_pi[r]
                        artefact = pi / (d + 1.0)
                        log_ordinary_part = math.log1p(-pi) + log_ordinary
                        log_null = log_ordinary_part
                        if artefact > 0.0:
                            log_null = np.logaddexp(log_null, math.log(artefact))
                        row_ord[row] = math.exp(log_ordinary_part)
                        row_art[row] = artefact
                        row_log_null[row] = log_null
                        row_null[row] = math.exp(log_null)
                        row_oshare[row] = 1.0 - pi
                        row_weight[row] = wt
                        row += 1
                dk_idx += 1
        dk_row_off[n_dk] = row

        amplitude, capped[lib, 0] = _detection_amplitude_grouped(
            u_depths, d_k_off, dk_row_off, mode_probs,
            row_ord, row_art, row_log_null, row_null, row_oshare, row_weight,
            lg_tbl, population_share, minimum, ceiling, target,
        )
        limits[lib, 0] = 2.0 * amplitude
        limits[lib, 1], capped[lib, 1] = _detection_amplitude_grouped(
            u_depths, d_k_off, dk_row_off, mode_probs,
            row_ord, row_art, row_log_null, row_null, row_oshare, row_weight,
            lg_tbl, 1.0, minimum, ceiling, target,
        )
    return limits, capped


def _depth_cuts(depth, weight, classes):
    """Cut depths of one library: its weighted eligible-cell depth quantiles (a bin's class is the number of cuts
    at or below its depth, relabelled over the non-empty classes)."""
    if len(depth) == 0 or classes <= 1:
        return np.zeros(0, np.int64)
    order = np.argsort(depth, kind="stable")
    cumulative = np.cumsum(weight[order]) / weight.sum()
    cuts = [
        depth[order][min(int(np.searchsorted(cumulative, q)), len(order) - 1)] for q in np.arange(1, classes) / classes
    ]
    return np.unique(cuts)


def _classes(depth, cuts):
    raw = np.searchsorted(cuts, depth, side="right")
    labels, cls = np.unique(raw, return_inverse=True)  # consecutive labels of the non-empty classes
    return cls.astype(np.int64), max(len(labels), 1)


def _fit(groups, regions, errors, balances, fractions, config, minimum, ceiling, population_share, threshold):
    """Profiles of the libraries: groups holds each library's (region, orientation, depth, minor, weight) histogram
    rows, sorted by region; regions is the number of regions. Returns null[n], alternative[n, G], share[n, G], the
    null's mixture weights, the class counts, the bins (orientation, depth, minor, merged weight) and class labels of
    each library, the null's artefact share and peak, and the report-only detection limits and cap flags."""
    n_lib = len(groups)
    bins, labels, counts, offsets, pair_offsets, pbs, pws = [], [], [], [0], [0], [], []
    region_start = np.zeros((n_lib, regions + 1), np.int64)
    for lib, (region, o, d, k, w) in enumerate(groups):
        if len(d) and (int(np.min(d)) < 0 or int(np.min(k)) < 0):
            raise ValueError("histogram depths and minor counts must be non-negative")
        if len(d) and (int(np.max(d)) >= _CODE or int(np.max(k)) >= _CODE):
            keys = np.empty(len(d), dtype=_BIN_KEY_DTYPE)
            keys["o"] = o
            keys["d"] = d
            keys["k"] = k
            unique, inverse = np.unique(keys, return_inverse=True)
            bo, bd, bk = unique["o"].copy(), unique["d"].copy(), unique["k"].copy()
        else:
            code = (o * _CODE + d) * _CODE + k
            unique, inverse = np.unique(code, return_inverse=True)
            bo, bd, bk = unique // _CODE // _CODE, unique // _CODE % _CODE, unique % _CODE
        merged = np.bincount(inverse, weights=w, minlength=len(unique)) if len(w) else np.zeros(0)
        cls, count = _classes(bd, _depth_cuts(bd, merged, config.heterozygote_depth_classes))
        bins.append((bo, bd, bk, merged))
        labels.append(cls)
        counts.append(count)
        offsets.append(offsets[-1] + len(unique))
        region_start[lib] = np.searchsorted(region, np.arange(regions + 1))
        pbs.append(inverse.astype(np.int64))
        pws.append(np.asarray(w, np.float64))
        pair_offsets.append(pair_offsets[-1] + len(w))
    column = [np.concatenate([part[i] for part in bins]) if bins else np.zeros(0) for i in range(4)]
    cls = np.concatenate(labels) if labels else np.zeros(0, np.int64)
    classes = np.asarray(counts, np.int64)
    Q = len(errors) + len(balances)
    G = len(fractions)
    null = np.empty(n_lib)
    alternative, share = (np.empty((n_lib, G)) for _ in range(2))
    artefact, peak = np.empty(n_lib), np.empty(n_lib)
    mix = np.empty((n_lib, int(classes.max(initial=1)) * Q))
    offsets = np.asarray(offsets, np.int64)
    orientation, depth, minor = column[0].astype(np.int64), column[1].astype(np.float64), column[2].astype(np.float64)
    pair_offsets = np.asarray(pair_offsets, np.int64)
    pair_bin = np.concatenate(pbs) if pbs else np.zeros(0, np.int64)
    pair_weight = np.concatenate(pws) if pws else np.zeros(0)
    region_shares = np.empty((n_lib, regions))
    with bounded_team(max(1, n_lib)):
        _profiles(
            offsets,
            orientation,
            depth,
            minor,
            cls,
            classes,
            region_start,
            pair_offsets,
            pair_bin,
            pair_weight,
            errors,
            balances,
            fractions,
            null,
            alternative,
            share,
            mix,
            artefact,
            peak,
            region_shares,
        )
    with bounded_team(n_lib):
        limits, capped = _detection_limits(
            offsets, orientation, depth, cls, region_start, pair_offsets, pair_bin, pair_weight,
            errors, balances, mix, region_shares, minimum, ceiling, population_share, _power_noncentrality(threshold),
        )
    return null, alternative, share, mix, classes, bins, labels, artefact, peak, limits, capped


# ---------------------------------------------------------------------------------------------
# Inherited-segment diagnostic
# ---------------------------------------------------------------------------------------------


def _truncated_binomial(k, d, p):
    """log P(k | d, p, k >= 1) without the binomial coefficient (common to both components)."""
    return k * np.log(p) + (d - k) * np.log1p(-p) - np.log1p(-((1.0 - p) ** d))


def _low_log_ratio(k, d, het):
    """Per cell: log likelihood of the low fraction het/2 over the heterozygous fraction het."""
    return _truncated_binomial(k, d, 0.5 * het) - _truncated_binomial(k, d, het)


def _event_weights(group, position, reach_bp):
    """1 / size of each cell's event (cells closer than ``reach_bp``, the read-sharing range, share reads); cells are
    sorted by (group, position)."""
    new = np.ones(len(position), bool)
    new[1:] = (group[1:] != group[:-1]) | (np.diff(position) >= reach_bp)
    event = np.cumsum(new) - 1
    return 1.0 / np.bincount(event)[event]


def _segments(n_samples, cells, flagged, config, reach_bp):
    k, d, het, position, sample, partner, partner_k, partner_d = cells
    hetlike = np.flatnonzero(_low_log_ratio(k, d, het) <= 0)
    hetlike = hetlike[np.lexsort((position[hetlike], partner[hetlike], sample[hetlike]))]
    pair = sample[hetlike] * (n_samples + 1) + partner[hetlike] + 1
    gaps = np.diff(position[hetlike])
    event = np.cumsum(np.r_[False, (pair[1:] != pair[:-1]) | (gaps >= reach_bp)])[:len(pair)]
    # If segment gaps are shorter than the sharing range, a segment is a fraction of
    # exactly one event. Otherwise every segment consists entirely of whole events.
    partial = np.bincount(event) if config.segment_gap_bp < reach_bp else None
    region = np.ones(len(hetlike), bool)
    region[1:] = (pair[1:] != pair[:-1]) | (np.diff(position[hetlike]) >= config.segment_gap_bp)
    bounds = np.flatnonzero(np.r_[region, True])
    all_order = all_pair = all_pos = None
    stride = int(n_samples) + 1
    segments = []
    for start, stop in zip(bounds[:-1], bounds[1:], strict=False):
        events = (
            float(event[stop - 1] - event[start] + 1)
            if partial is None else float(stop - start) / int(partial[event[start]])
        )
        s, p = int(sample[hetlike[start]]), int(partner[hetlike[start]])
        if events < config.segment_minimum_events or flagged[s]:
            continue
        first_position, last_position = position[hetlike[start]], position[hetlike[stop - 1]]
        # Every near-private cell of the pair in the region, whatever its reads.
        if all_order is None:
            raw_pair = sample.astype(np.int64, copy=False) * stride + partner.astype(np.int64, copy=False) + 1
            all_order = np.lexsort((position, raw_pair))
            all_pair = raw_pair[all_order]
            all_pos = position[all_order]
        key = s * stride + p + 1
        p_lo = int(np.searchsorted(all_pair, key, side="left"))
        p_hi = int(np.searchsorted(all_pair, key, side="right"))
        m_lo = p_lo + int(np.searchsorted(all_pos[p_lo:p_hi], first_position, side="left"))
        m_hi = p_lo + int(np.searchsorted(all_pos[p_lo:p_hi], last_position, side="right"))
        members = all_order[m_lo:m_hi]
        partner_fraction = None
        if p >= 0:
            partner_fraction = float(partner_k[members].sum() / partner_d[members].sum())
        segments.append(
            InheritedSegment(
                sample=s,
                partner=p,
                start=int(first_position),
                end=int(last_position),
                events=events,
                cells=int(len(members)),
                minor_read_fraction=float(k[members].sum() / d[members].sum()),
                partner_minor_read_fraction=partner_fraction,
            )
        )
    return tuple(segments)


# ---------------------------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------------------------


_SAMPLE_STRIP_TRIGGER = 4_000_000
_SAMPLE_STRIP_BUDGET = 2_000_000


def assess_counts(
    counts,
    positions,
    passing,
    heterozygote_balance,
    error_rate,
    config: SampleQualityParameters,
    *,
    read_sharing,
    balance_interval=None,
    balance_reason=None,
    chunk_sites: int = _CHUNK_SITES,
    reverse: bool = False,
) -> SampleQualityDecision:
    """Assess raw counts without allocating arrays across the full sample/site axes.

    counts: int32 (samples, input sites, 2), REF then ALT; passing: bool[input sites] selecting the r1-r4-passing
    sites; heterozygote_balance: r4's clean ALT fraction h0; error_rate: r3's clean wrong-allele rate eps0;
    balance_interval, balance_reason: the own-heterozygote balance interval and why it is wider than h0 (default
    (h0, h0); see ``balance_support``). Dense scratch is bounded by ``chunk_sites`` passing sites; eligible cells within
    the read-sharing reach wait for later tiles (at most about four reach-widths of cells, the whole contig's when the
    range is unresolved); retained summaries are the per-library histograms and at most two near-private carriers per
    passing site.
    """
    selected = np.flatnonzero(passing)
    passing_positions = np.asarray(positions[selected], np.int64)
    n_samples = int(counts.shape[0])
    n_sel = len(selected)
    level = config.carrier_tail_level / max(n_samples - 1, 1)
    anchors = _region_anchors(passing_positions, config.artefact_regions)
    collector = _Collector(
        n_samples,
        error_rate,
        level,
        heterozygote_balance,
        read_sharing,
        np.zeros(0, np.int64),
        reverse=reverse,
        region_anchors=anchors,
    )
    is_sorted = n_sel <= 1 or bool(np.all(passing_positions[1:] >= passing_positions[:-1]))
    use_strips = False
    if collector.reach > 0 and n_samples > 1 and n_sel > 0 and is_sorted:
        span = int(passing_positions[-1]) - int(passing_positions[0]) + 1
        if n_sel <= 1 or collector.reach >= span:
            max_window = n_sel
        else:
            left = np.searchsorted(passing_positions, passing_positions - collector.reach, side="left")
            max_window = int((np.arange(n_sel, dtype=np.int64) - left + 1).max())
        use_strips = n_samples * max_window > _SAMPLE_STRIP_TRIGGER
    if use_strips:
        # Exact two-pass sample-strip collection bounds open-cell scratch to O(L + _SAMPLE_STRIP_BUDGET) when
        # unresolved or contig-wide read-sharing reach would otherwise retain O(N L) cells (AUDIT-05 §3.4).
        minor_is_alt_all = np.zeros(n_sel, dtype=np.bool_)
        equal_all = np.zeros(n_sel, dtype=np.bool_)
        sc_dtype = np.int64 if n_samples >= 2**31 else np.int32
        nh_a_all = np.zeros(n_sel, dtype=np.int32)
        hid_a_all = np.full(n_sel, -1, dtype=sc_dtype)
        ls_a_all = np.zeros(n_sel, dtype=np.float64)
        nh_r_all = np.zeros(n_sel, dtype=np.int32)
        hid_r_all = np.full(n_sel, -1, dtype=sc_dtype)
        ls_r_all = np.zeros(n_sel, dtype=np.float64)
        for start in range(0, n_sel, chunk_sites):
            stop = min(n_sel, start + chunk_sites)
            columns = selected[start:stop]
            alt = np.asarray(counts[:, columns, 1].T, np.int64)
            dep = np.asarray(counts[:, columns, :].sum(axis=2, dtype=np.int64).T, np.int64)
            mia, eq, nh_a, hid_a, ls_a, nh_r, hid_r, ls_r = collector.add(
                alt, dep, passing_positions[start:stop], record_open=False
            )
            minor_is_alt_all[start:stop] = mia
            equal_all[start:stop] = eq
            nh_a_all[start:stop] = nh_a
            hid_a_all[start:stop] = hid_a
            ls_a_all[start:stop] = ls_a
            nh_r_all[start:stop] = nh_r
            hid_r_all[start:stop] = hid_r
            ls_r_all[start:stop] = ls_r
        full_sites = n_sel == counts.shape[1]
        strip = max(1, _SAMPLE_STRIP_BUDGET // max(1, n_sel))
        empty_nbr = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float64))
        has_eq = bool(np.any(equal_all))
        non_eq = ~equal_all

        def _strip_weights(dep_s, k_s, mask_site, nh_v, hid_v, ls_v, s_ids):
            cand = (dep_s > 0) & mask_site[None, :] & (
                (nh_v[None, :] == 0) | ((nh_v[None, :] == 1) & (hid_v[None, :] == s_ids))
            )
            so, si = np.nonzero(cand)
            if not len(so):
                return so, si, np.zeros(0, dtype=np.float64)
            d_c = dep_s[so, si]
            k_c = k_s[so, si]
            w_c = np.exp(np.minimum(ls_v[si], 0.0))
            # For nh == 0 sites, divide out this sample's own (1 - p_carrier) factor if it is soft.
            in_soft = (nh_v[si] == 0) & (k_c >= collector._table_lo[d_c]) & (k_c < collector._table_hi[d_c])
            for idx in np.flatnonzero(in_soft).tolist():
                p_c = collector._soft_carrier_prob(int(d_c[idx]), int(k_c[idx]))
                if 0.0 < p_c < 1.0:
                    w_c[idx] = math.exp(min(ls_v[si[idx]] - math.log1p(-p_c), 0.0))
            return so, si, w_c

        for s_lo in range(0, n_samples, strip):
            s_hi = min(n_samples, s_lo + strip)
            sub = counts[s_lo:s_hi] if full_sites else counts[s_lo:s_hi, selected]
            ref_s = np.asarray(sub[..., 0], dtype=np.int64)
            alt_s = np.asarray(sub[..., 1], dtype=np.int64)
            dep_s = ref_s + alt_s
            s_ids = np.arange(s_lo, s_hi, dtype=sc_dtype)[:, None]
            minor_s = np.where(minor_is_alt_all[None, :], alt_s, ref_s)
            so_m, si_m, w_m = _strip_weights(dep_s, minor_s, non_eq, nh_a_all, hid_a_all, ls_a_all, s_ids)
            if not has_eq:
                if len(so_m):
                    samp = np.ascontiguousarray(so_m + s_lo, dtype=np.int64)
                    pos = np.ascontiguousarray(passing_positions[si_m], dtype=np.int64)
                    orient = minor_is_alt_all[si_m].astype(np.int64)
                    d_c = dep_s[so_m, si_m]
                    k_c = minor_s[so_m, si_m]
                    collector._weigh(samp, pos, orient, d_c, k_c, empty_nbr, cell_weight=w_m, self_excl=w_m, presorted=True)
            else:
                so_a, si_a, w_a = _strip_weights(dep_s, alt_s, equal_all, nh_a_all, hid_a_all, ls_a_all, s_ids)
                so_r, si_r, w_r = _strip_weights(dep_s, ref_s, equal_all, nh_r_all, hid_r_all, ls_r_all, s_ids)
                w_a *= 0.5
                w_r *= 0.5
                # Build per-(s_off, site) total weight on equal sites for exact distance-0 self_excl parity.
                eq_tot: dict[tuple[int, int], float] = {}
                for a_s, a_i, a_w in zip(so_a.tolist(), si_a.tolist(), w_a.tolist(), strict=True):
                    eq_tot[(a_s, a_i)] = eq_tot.get((a_s, a_i), 0.0) + a_w
                for r_s, r_i, r_w in zip(so_r.tolist(), si_r.tolist(), w_r.tolist(), strict=True):
                    eq_tot[(r_s, r_i)] = eq_tot.get((r_s, r_i), 0.0) + r_w
                se_a = np.array([eq_tot[(a_s, a_i)] for a_s, a_i in zip(so_a.tolist(), si_a.tolist(), strict=True)], dtype=np.float64)
                se_r = np.array([eq_tot[(r_s, r_i)] for r_s, r_i in zip(so_r.tolist(), si_r.tolist(), strict=True)], dtype=np.float64)
                parts = []
                if len(so_m):
                    parts.append((so_m + s_lo, passing_positions[si_m], minor_is_alt_all[si_m].astype(np.int64), dep_s[so_m, si_m], minor_s[so_m, si_m], w_m, w_m))
                if len(so_a):
                    parts.append((so_a + s_lo, passing_positions[si_a], np.ones(len(so_a), dtype=np.int64), dep_s[so_a, si_a], alt_s[so_a, si_a], w_a, se_a))
                if len(so_r):
                    parts.append((so_r + s_lo, passing_positions[si_r], np.zeros(len(so_r), dtype=np.int64), dep_s[so_r, si_r], ref_s[so_r, si_r], w_r, se_r))
                if parts:
                    merged = tuple(np.concatenate([p[idx] for p in parts]) for idx in range(7))
                    ord_p = np.lexsort((merged[1], merged[0]))
                    collector._weigh(
                        np.ascontiguousarray(merged[0][ord_p], dtype=np.int64),
                        np.ascontiguousarray(merged[1][ord_p], dtype=np.int64),
                        np.ascontiguousarray(merged[2][ord_p], dtype=np.int64),
                        np.ascontiguousarray(merged[3][ord_p], dtype=np.int64),
                        np.ascontiguousarray(merged[4][ord_p], dtype=np.int64),
                        empty_nbr,
                        cell_weight=merged[5][ord_p],
                        self_excl=merged[6][ord_p],
                        presorted=True,
                    )
        return _assess(
            n_samples,
            (),
            passing_positions,
            heterozygote_balance,
            error_rate,
            config,
            balance_interval,
            balance_reason,
            read_sharing=read_sharing,
            reverse=reverse,
            collector=collector,
        )

    def tiles():
        for start in range(0, n_sel, chunk_sites):
            columns = selected[start : start + chunk_sites]
            alt = np.asarray(counts[:, columns, 1].T, np.int64)
            dep = np.asarray(counts[:, columns, :].sum(axis=2, dtype=np.int64).T, np.int64)
            yield alt, dep, passing_positions[start : start + chunk_sites]

    for alt, dep, pos_tile in tiles():
        collector.add(alt, dep, pos_tile)
    return _assess(
        n_samples,
        (),
        passing_positions,
        heterozygote_balance,
        error_rate,
        config,
        balance_interval,
        balance_reason,
        read_sharing=read_sharing,
        reverse=reverse,
        collector=collector,
    )


def reflect_alt_balance(result: SampleQualityDecision) -> SampleQualityDecision:
    """Express the fitted ALT quantities in the opposite allele coding."""
    return replace(
        result,
        heterozygote_balance=1.0 - result.heterozygote_balance,
        heterozygote_fit=1.0 - result.heterozygote_fit,
        balance_interval=(1.0 - result.balance_interval[1], 1.0 - result.balance_interval[0]),
    )


def _grids(error_rate, interval, config):
    """The error, own-heterozygote and foreign grids with a_min and a_hi, or the reason the QC cannot run.

    a_min, the smallest foreign-allele amplitude tested (the detection floor, reported as ``minimum_fraction``), is
    the larger of half ``minimum_foreign_fraction`` and the clean error rate times the error separation: own errors
    must stay resolvable below it. A noisy library (long reads) is therefore tested above a higher floor rather than
    refused (4.22); the QC refuses only when no resolvable foreign range is left below a_hi."""
    minimum = max(0.5 * config.minimum_foreign_fraction, _ERROR_SEPARATION * error_rate)
    # Bound the foreign amplitude by the lower clean balance in either orientation.
    floor = config.heterozygote_floor_ratio * min(interval[0], 1.0 - interval[1])
    ceiling = 0.5 * floor
    # Hard abort only when no positive foreign range exists (ceiling <= minimum); for
    # minimum < ceiling < _MINIMUM_FOREIGN_RANGE * minimum, attenuate LRT smoothly in _assess (D03-02).
    if not ceiling > minimum:
        return None, (
            f"foreign ceiling {ceiling:.3g} (half the balance floor) not above {_MINIMUM_FOREIGN_RANGE:g} x "
            f"the detection floor {minimum:.3g} (the larger of half the minimum foreign fraction and "
            f"{_ERROR_SEPARATION:g} x the clean error rate {error_rate:.3g})"
        )
    bottom = _ERROR_GRID_BOTTOM * error_rate
    # Fixed smooth geometric step count eliminates discrete grid-size jumps across powers of _ERROR_GRID_RATIO (D03-54).
    errors = np.exp(np.linspace(math.log(bottom), math.log(minimum), _ERROR_GRID_STEPS + 1))
    means = np.unique(np.array([interval[0], 0.5 * (interval[0] + interval[1]), interval[1]]))
    balances = np.array([(h, rho) for h in means for rho in _HET_DISPERSION_GRID])
    fractions = np.exp(np.linspace(math.log(minimum), math.log(ceiling), _FOREIGN_GRID + 1))[1:]
    return (errors, balances, fractions, minimum, ceiling), None


def _assess(
    n_samples,
    tiles,
    passing_positions,
    heterozygote_balance,
    error_rate,
    config,
    balance_interval,
    balance_reason,
    *,
    read_sharing,
    reverse=False,
    collector=None,
):
    interval = (
        tuple(float(h) for h in balance_interval)
        if balance_interval is not None
        else (float(heterozygote_balance), float(heterozygote_balance))
    )
    level = config.carrier_tail_level / max(n_samples - 1, 1)
    if collector is None:
        anchors = _region_anchors(passing_positions, config.artefact_regions)
        collector = _Collector(
            n_samples,
            error_rate,
            level,
            heterozygote_balance,
            read_sharing,
            np.zeros(0, np.int64),
            reverse=reverse,
            region_anchors=anchors,
        )
        for alt, dep, positions in tiles:
            collector.add(alt, dep, positions)
    (sample, region, orientation, depth, minor, weight), cells, minor_allele = collector.finish()
    nan = np.full(n_samples, np.nan)
    (lrt, fraction, share, balance_fit, dispersion, error_fit, artefact, peak) = (
        nan.copy() for _ in range(8)
    )
    flagged = np.zeros(n_samples, bool)
    reason = grids = None
    n_obs = int((collector.observed > 0).sum())
    n_floor = max(1, config.minimum_samples // 2) if config.minimum_samples > 1 else 0
    w_samples = 1.0
    if n_obs <= n_floor or (config.minimum_samples >= 2 and n_obs < 2):
        reason = f"fewer than {config.minimum_samples} samples with observed cells"
    elif not len(sample):
        reason = "no eligible cells"
    else:
        if n_obs < config.minimum_samples:
            w_samples = _smoothstep((n_obs - n_floor) / max(config.minimum_samples - n_floor, 1))
        grids, reason = _grids(error_rate, interval, config)
    threshold = minimum = ceiling = population_share = None
    limits = np.full((n_samples, 2), np.nan)
    capped = np.zeros((n_samples, 2), bool)
    if reason is None:
        errors, balances, fractions, minimum, ceiling = grids
        w_range = _smoothstep((ceiling / minimum - 1.0) / max(_MINIMUM_FOREIGN_RANGE - 1.0, 1e-12))
        w_att = w_samples * w_range
        log_step = math.log(fractions[1] / fractions[0]) if len(fractions) > 1 else 0.0
        threshold = float(chi2.isf(2.0 * config.carrier_tail_level / (len(fractions) * n_samples), 1))
        offsets = np.searchsorted(sample, np.arange(n_samples + 1))
        groups = [
            tuple(column[offsets[s] : offsets[s + 1]] for column in (region, orientation, depth, minor, weight))
            for s in range(n_samples)
        ]
        eligible = collector.eligible > 0
        # The segment collector uses partner == -1 for a sole carrier at the cohort carrier threshold.
        private = np.bincount(cells[4][cells[5] == -1], minlength=n_samples)
        population_share = float(np.median(private[eligible] / collector.eligible[eligible]))
        (null, alternative, alternative_share, mix, classes, bins, labels, artefact_share, artefact_peak,
         limits, capped) = _fit(
            groups, collector.regions, errors, balances, fractions, config, minimum, ceiling, population_share,
            threshold,
        )
        E, Q = len(errors), len(errors) + len(balances)
        for s in np.flatnonzero(np.isfinite(null)):
            # the null's fitted error and own-heterozygote distributions, pooled over the depth classes
            class_cells = np.bincount(labels[s], weights=bins[s][3], minlength=classes[s])
            mixture = mix[s, : classes[s] * Q].reshape(classes[s], Q)
            error_mass = (mixture[:, :E] * class_cells[:, None]).sum(axis=0)
            error_fit[s] = float(error_mass @ errors / error_mass.sum()) if error_mass.sum() > 0 else np.nan
            het_mass = (mixture[:, E:] * class_cells[:, None]).sum(axis=0)
            if het_mass.sum() > 0:
                balance_fit[s] = float(het_mass @ balances[:, 0] / het_mass.sum())
                dispersion[s] = float(het_mass @ balances[:, 1] / het_mass.sum())
            profile = np.maximum(alternative[s], null[s])
            best = ties.conv_argmax(profile, reverse=reverse)
            peak_ll = float(profile[best])
            sh_val = float(alternative_share[s, best]) if peak_ll > null[s] else 0.0
            frac_val = float(fractions[best])
            # Interpolate the reported amplitude and share only. The working
            # threshold and null polish refer to the G actual fits (EC14).
            lrt[s] = w_att * 2.0 * (peak_ll - null[s])
            if sh_val > 0.0 and 0 < best < len(fractions) - 1 and log_step > 0.0:
                y0, y1, y2 = float(profile[best - 1]), peak_ll, float(profile[best + 1])
                denom = y0 - 2.0 * y1 + y2
                if denom < -1e-12 and y1 >= y0 and y1 >= y2:
                    delta = min(max(0.5 * (y0 - y2) / denom, -0.5), 0.5)
                    frac_val = float(fractions[best] * math.exp(delta * log_step))
                    if delta >= 0.0:
                        sh_val = float((1.0 - delta) * alternative_share[s, best] + delta * alternative_share[s, best + 1])
                    else:
                        sh_val = float((1.0 + delta) * alternative_share[s, best] - delta * alternative_share[s, best - 1])
            share[s] = sh_val
            # A zero-weight component has no identifiable amplitude. A flat
            # profile can select different grid cells under REF/ALT roundoff.
            if share[s] > 0.0:
                fraction[s] = frac_val
            artefact[s], peak[s] = artefact_share[s], artefact_peak[s]
        flagged = np.isfinite(lrt) & (lrt >= threshold)
    return SampleQualityDecision(
        applied=reason is None,
        reason=reason,
        passing_sites=collector.passing_sites,
        heterozygote_balance=float(heterozygote_balance),
        balance_interval=interval,
        balance_reason=balance_reason,
        error_rate=float(error_rate),
        flagged=flagged,
        lrt=lrt,
        foreign_fraction=fraction,
        foreign_share=share,
        heterozygote_fit=balance_fit,
        heterozygote_dispersion=dispersion,
        error_fit=error_fit,
        artefact_share=artefact,
        artefact_peak=peak,
        detection_limit_same_population=limits[:, 0],
        detection_limit_divergent=limits[:, 1],
        detection_limit_same_population_capped=capped[:, 0],
        detection_limit_divergent_capped=capped[:, 1],
        c_pop=population_share,
        observed_cells=collector.observed,
        eligible_cells=collector.eligible,
        eligible_windows=np.asarray(np.bincount(sample, weights=weight, minlength=n_samples), dtype=np.float64),
        minor_cells=collector.minor_cells,
        near_private_cells=np.asarray(np.bincount(cells[4], minlength=n_samples), dtype=np.int64),
        significance_threshold=threshold,
        minimum_fraction=minimum,
        fraction_ceiling=ceiling,
        carrier_level=float(level),
        artefact_regions=int(collector.regions),
        segments=_segments(n_samples, cells, flagged, config, max(int(read_sharing.range_bp), 1)),
        config=config,
        tie_events=TieCounts(tuple(TieCount(kind, **values) for kind, values in minor_allele.items())),
    )


__all__ = ["InheritedSegment", "SampleQualityDecision", "balance_support", "carrier_thresholds", "assess_counts"]
