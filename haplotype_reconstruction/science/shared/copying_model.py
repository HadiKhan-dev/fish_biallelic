"""The normalised diploid copying model of one block (fixed founder panel).

Each of a sample's two homologues copies a founder row or the *unknown* state (an unexplained copy drawing its allele
from the site's leave-one-out cohort ALT frequency f = q2 + q1 / 2, and two unexplained copies drawing the cohort
genotype (q0, q1, q2), falling back to the uniform f = 1/2 law UNIFORM_HOMOZYGOTE = 0.25 only when no cohort law is
supplied; NOT one shared unknown founder; science.shared.misfit). The prior state probability is
pi = ((1 - u) f, u) with founder frequencies f and fixed unknown mass u; between adjacent sites
a homologue redraws its state from pi with probability r = 1 - exp(-g x Morgans) (g = the
copying redraw intensity per Morgan), so the ordered-pair transition is ((1-r) I + r 1 pi^T) per homologue.
Emissions are the sample's normalised genotype likelihoods of the pair's dosage (an unknown copy
mixes its two alleles); unobserved cells emit 1.

Owns LS01/LS02/LS23 and the release E-step; no storage, environment, clock or logging.
Method: docs/methods/selection.md#ls01.
The caller configures the Numba team before entering science; threads bounds scratch slots.
The long kernels deliberately retain their recurrence and ascending-sample accumulation order.

Two kernels evaluate the model:
* the lane kernels (score, fit statistics): samples in lane blocks of up to 64 side by side so the
  compiler vectorises each recursion across samples; trajectories store upper triangles (the two
  homologues are exchangeable); a lane block's forward trajectory is kept only until its backward
  pass, which follows at once (``_evaluate_lanes``: storage for one lane block per thread, not
  O(N L S^2) for the whole sample);
* the release E-step: per-sample full posteriors for the release statistics (per-sample exact
  one-bit gains and carrier probabilities, copy occupancy, MAP unknown-copy counts).
Every total over samples adds the samples one by one in ascending order, so no result depends
on the thread count. Memory: forward trajectories of up to 64 samples x L x S(S+1)/2 per thread
(S = K + 1), in one buffer shared by the sequential fits of a block search
(``WorkspaceBuffers``). A backward pass computes only the statistics its caller asks for
(``COUNTS``, ``FLIPS`` or ``EXACT``): the exact one-bit gains cost about a third of a full pass
and are needed only at stationary points and for the reported allele probabilities.
"""

from __future__ import annotations

import copyreg
from collections.abc import Callable
from typing import NotRequired, TypedDict, cast

import numpy as np
from numba import prange
from numpy.typing import NDArray

from ...core.errors import InvariantError
from ...core.kernels import bounded_team, kernel, ro_view
from ...core.ties import BlockQuanta
from .misfit import cohort_law, site_frequency
from .parameters import (
    CHAIN_HIGH,
    CHAIN_LOW,
    COMBINE_TILE,
    LANE_ALIGN,
    LANE_MIN_WIDTH,
    LANE_WIDTH,
    LOG_RATIO_NEAR,
    RELEASE_SAMPLE_BATCH,
)

__all__ = [
    "COUNTS",
    "FLIPS",
    "EXACT",
    "PreparedBlock",
    "PathWorkspace",
    "WorkspaceBuffers",
    "PathState",
    "ReleaseStatistics",
    "PathModelInvariantError",
    "balanced_width",
    "log_likelihood",
    "release_statistics",
    "workspace_bytes",
]


class PathState(TypedDict):
    """Sufficient statistics of a fixed panel; nats and expected counts (LS01/LS02)."""

    log_likelihood: float
    initial_copy_counts: NDArray[np.float64]
    redraw_destination_counts: NDArray[np.float64]
    flip_gains: NotRequired[NDArray[np.float64]]
    data_flip_gains: NotRequired[NDArray[np.float64]]
    data_conditional_flip_gains: NotRequired[NDArray[np.float64]]
    occupancy: NotRequired[NDArray[np.float64]]
    conditional_flip_gains: NotRequired[NDArray[np.float64]]


class ReleaseStatistics(TypedDict):
    """Release E-step arrays; sites/rows retain the supplied panel order (LS23)."""

    conditional_flip_gains: NDArray[np.float64]
    supporters: NDArray[np.int64]
    carrier_mass: NDArray[np.float64]
    direct_support: NDArray[np.float64]
    occupancy: NDArray[np.float64]
    has_depth: NDArray[np.bool_]
    unknown_slots: NDArray[np.int8]
    unknown_band_sites: int
    unknown_gaps: NDArray[np.float64]
    band_cells: int
    sample_gains: NotRequired[NDArray[np.float64]]


class PathModelInvariantError(InvariantError):
    """Identify either ordered E-step refusal without returning poisoned statistics."""

    def __init__(
        self,
        kind: str,
        prepared: PreparedBlock,
        panel: NDArray[np.int64],
        frequencies: NDArray[np.float64],
        offending: dict[str, list[int]],
    ) -> None:
        self.kind = kind
        self.block = prepared.block_id
        self.k = len(panel)
        self.panel_key = np.ascontiguousarray(panel, dtype=np.int64).tobytes().hex()
        self.frequencies = tuple(float(x) for x in frequencies)
        self.offending = offending
        super().__init__(
            f"{kind}: block={self.block!r}, K={self.k}, panel={self.panel_key}, "
            f"frequencies={self.frequencies}, offending={offending}"
        )

    def __reduce__(self):
        # Raised in graph workers: unpickle without __init__ (the default calls cls(message), a TypeError).
        return copyreg.__newobj__, (type(self), *self.args), self.__dict__


# Statistics levels of a backward pass (each includes the lower ones).
COUNTS = 0  # expected initial copies and redraw destinations (the frequency M-step)
FLIPS = 1  # + expected complete-emission flip gains and copy occupancy (GEM flips, merge bounds)
EXACT = 2  # + exact one-bit conditional gains (stationary points, reported allele probabilities)


@kernel(overloads="f64, f64", cache=True, nogil=True)
def _log_ratio(new, old):
    if new == 0:
        return -np.inf
    difference = new - old
    if abs(difference) <= LOG_RATIO_NEAR * old:
        return np.log1p(difference / old)
    return np.log(new) - np.log(old)




@kernel(overloads="f64*3", cache=True, inline="always", nogil=True)
def _chain(product, total, ratio):
    """(product, total) after one more sample's ratio, product * exp(total) being the running product of every ratio
    so far. A founder-site's exact gain is the log of the product over its observed samples in ascending
    order: one log per founder-site instead of one per sample, the same chain for any thread count or lane width."""
    if ratio < CHAIN_LOW or ratio > CHAIN_HIGH:
        return product, total + np.log(ratio)
    product *= ratio
    if product < CHAIN_LOW or product > CHAIN_HIGH:
        return 1.0, total + np.log(product)
    return product, total


@kernel(overloads="i64, i64, f64[1]:ro", cache=True, nogil=True)
def _emission(a, b, gl):
    # gl is a cell of PreparedBlock.gl: (g0, g1, g2, m0, m1, ww), the genotype likelihoods followed by the cell's
    # likelihood with one unexplained copy beside a known allele 0 or 1 and with two unexplained copies
    # (_augment_likelihoods; science.shared.misfit).
    if a < 0 and b < 0:
        return gl[5]
    if a < 0:
        return gl[3 + b]
    if b < 0:
        return gl[3 + a]
    return gl[a + b]


@kernel(overloads="f64[4]:ro, i64", cache=True, nogil=True)
def _emission_lanes_kernel(emissions, width):
    """Lane layout et of a block's emissions; padding lanes are never read."""
    n, length = emissions.shape[:2]
    blocks = (n + width - 1) // width
    et = np.ones((blocks, length, 3, 3, width))
    for sample in range(n):
        block, lane = sample // width, sample % width
        for site in range(length):
            for a in range(3):
                for b in range(3):
                    et[block, site, a, b, lane] = emissions[sample, site, a, b]
    return et


def _emission_lanes(emissions, width):
    """Lane layout et of a block's emissions; padding lanes are never read."""
    return _emission_lanes_kernel(ro_view(emissions), width)


@kernel(overloads="b[2]:ro, f64[4]:ro, f64[3]:ro, i64", cache=True, nogil=True)
def _ratio_lanes_kernel(observed, ratios, self_ratios, width):
    """Lane layouts rt, st, ot of a block's Q log ratios and observed mask."""
    n, length = observed.shape
    blocks = (n + width - 1) // width
    rt = np.zeros((blocks, length, 2, 3, width))
    st = np.zeros((blocks, length, 2, width))
    ot = np.zeros((blocks, length, width), dtype=np.bool_)
    for sample in range(n):
        block, lane = sample // width, sample % width
        for site in range(length):
            for h in range(2):
                st[block, site, h, lane] = self_ratios[sample, site, h]
                for p in range(3):
                    rt[block, site, h, p, lane] = ratios[sample, site, h, p]
            ot[block, site, lane] = observed[sample, site]
    return rt, st, ot


def _ratio_lanes(observed, ratios, self_ratios, width):
    """Lane layouts rt, st, ot of a block's Q log ratios and observed mask."""
    return _ratio_lanes_kernel(ro_view(observed), ro_view(ratios), ro_view(self_ratios), width)


@kernel(overloads="i64*3", cache=True, inline="always", nogil=True)
def _pair(a, b, s):
    """Upper-triangle pair index of the states (min(a, b), max(a, b))."""
    if a > b:
        a, b = b, a
    return a * s - a * (a - 1) // 2 + (b - a)


# Shared O(S^2) diploid independent-redraw transition primitives for T = (1 - r) I + r 1 pi^T.
# Used by the 64-lane SIMD kernels (_forward_block, _backward_block), the single-sample packed
# upper-triangle kernels (_predict_sym_into, _backward_sym_into), and the dense 2D cavity HMM
# (science.assembly.alleles.cavity). Marked inline="always" so LLVM emits identical vectorized loops.
@kernel(overloads="f64", cache=True, inline="always", nogil=True)
def redraw_coefficients(rate):
    """(stay^2, stay * rate, rate^2) weights for one diploid independent-redraw step."""
    stay = 1.0 - rate
    return stay * stay, stay * rate, rate * rate


@kernel(overloads="f64*8", cache=True, inline="always", nogil=True)
def redraw_forward_cell(x_ab, row_a, col_b, pi_a, pi_b, ss, sr, rr_pi_ab):
    """One cell (a, b) of T^T X T with hoisted rr_pi_ab = r^2 * total * pi_a * pi_b."""
    return ss * x_ab + sr * (row_a * pi_b + pi_a * col_b) + rr_pi_ab


@kernel(overloads="f64*6", cache=True, inline="always", nogil=True)
def redraw_backward_cell(x_ab, row_a, col_b, ss, sr, rr_total):
    """One cell (a, b) of T X T^T with rr_total = r^2 * (pi^T X pi)."""
    return ss * x_ab + sr * (row_a + col_b) + rr_total


@kernel(overloads="f64[2], f64[1], f64, f64[1], f64[1], b, f64[2]", cache=True, inline="always", nogil=True)
def redraw_forward_2d_inplace(x, pi, rate, row, col, sym, out):
    """Zero-allocation dense (S, S) forward redraw T^T X T (upper-triangle fast path when ``sym`` is True)."""
    s = len(pi)
    ss, sr, rr = redraw_coefficients(rate)
    total = 0.0
    if sym:
        for i in range(s):
            acc = 0.0
            for j in range(s):
                acc += x[i, j]
            row[i] = acc
            total += acc
        rr_tot = rr * total
        for i in range(s):
            ri = row[i]
            pii = pi[i]
            for j in range(i, s):
                pij = pi[j]
                val = redraw_forward_cell(x[i, j], ri, row[j], pii, pij, ss, sr, rr_tot * (pii * pij))
                out[i, j] = val
                out[j, i] = val
        return
    for j in range(s):
        col[j] = 0.0
    for i in range(s):
        acc = 0.0
        for j in range(s):
            val = x[i, j]
            acc += val
            col[j] += val
        row[i] = acc
        total += acc
    rr_tot = rr * total
    for i in range(s):
        ri = row[i]
        pii = pi[i]
        for j in range(s):
            pij = pi[j]
            out[i, j] = redraw_forward_cell(x[i, j], ri, col[j], pii, pij, ss, sr, rr_tot * (pii * pij))


@kernel(overloads="f64[2], f64[1], f64, f64[1], f64[1], b, f64[2]", cache=True, inline="always", nogil=True)
def redraw_backward_2d_inplace(x, pi, rate, row, col, sym, out):
    """Zero-allocation dense (S, S) backward redraw T X T^T (upper-triangle fast path when ``sym`` is True)."""
    s = len(pi)
    ss, sr, rr = redraw_coefficients(rate)
    total = 0.0
    if sym:
        for i in range(s):
            acc = 0.0
            for j in range(s):
                acc += x[i, j] * pi[j]
            row[i] = acc
            total += pi[i] * acc
        rr_tot = rr * total
        for i in range(s):
            ri = row[i]
            for j in range(i, s):
                val = redraw_backward_cell(x[i, j], ri, row[j], ss, sr, rr_tot)
                out[i, j] = val
                out[j, i] = val
        return
    for j in range(s):
        col[j] = 0.0
    for i in range(s):
        pii = pi[i]
        acc = 0.0
        for j in range(s):
            val = x[i, j]
            acc += val * pi[j]
            col[j] += pii * val
        row[i] = acc
        total += pii * acc
    rr_tot = rr * total
    for i in range(s):
        ri = row[i]
        for j in range(s):
            out[i, j] = redraw_backward_cell(x[i, j], ri, col[j], ss, sr, rr_tot)


@kernel(overloads="f64[1], f64[1], i64", cache=True, inline="always", error_model="numpy", nogil=True)
def _reciprocals(denominator, inverse, lanes):
    """One inverse per lane; subnormal divisors retain direct division.

    A ratio can be finite even when the denominator's reciprocal overflows.
    Return the block-wide flag only to keep the vectorized regular fast path.
    Every irregular-path operation still chooses multiplication or division per
    lane, so a subnormal neighbour cannot change a regular lane (scoped L2, SE1).
    Zero denominators retain the ordered public refusal predicates.
    """
    regular = True
    for j in range(lanes):
        if denominator[j] >= np.finfo(np.float64).tiny:
            inverse[j] = 1.0 / denominator[j]
        else:
            inverse[j] = 0.0
            regular = False
    return regular


@kernel(
    overloads="f64[2], f64[1], f64[1], b, f64[2], f64[2], i64, i64, f64",
    cache=True, error_model="numpy", nogil=True,
)
def _normalise_pairs(values, denominator, inverse, regular, normalized, marginal, s, lanes, copies):
    """Normalize triangular pairs and sum both endpoints in one sweep.

    Off-diagonal cells represent one ordered pair and contribute to both row
    marginals. ``copies`` is one for filtered row masses, two for copy counts.
    Source and normalized arrays may be the same forward buffer. Each lane uses
    reciprocal multiplication at or above float64 tiny, direct division below;
    this rule also governs redraw counts and backward rescaling (SE1 L2).
    """
    for a in range(s):
        for j in range(lanes):
            marginal[a, j] = 0.0
    index = 0
    if regular:
        for a in range(s):
            for b in range(a, s):
                if a == b:
                    for j in range(lanes):
                        value = values[index, j] * inverse[j]
                        normalized[index, j] = value
                        marginal[a, j] += copies * value
                else:
                    for j in range(lanes):
                        value = values[index, j] * inverse[j]
                        normalized[index, j] = value
                        marginal[a, j] += copies * value
                        marginal[b, j] += copies * value
                index += 1
    else:
        for a in range(s):
            for b in range(a, s):
                if a == b:
                    for j in range(lanes):
                        value = (
                            values[index, j] * inverse[j]
                            if denominator[j] >= np.finfo(np.float64).tiny
                            else values[index, j] / denominator[j]
                        )
                        normalized[index, j] = value
                        marginal[a, j] += copies * value
                else:
                    for j in range(lanes):
                        value = (
                            values[index, j] * inverse[j]
                            if denominator[j] >= np.finfo(np.float64).tiny
                            else values[index, j] / denominator[j]
                        )
                        normalized[index, j] = value
                        marginal[a, j] += copies * value
                        marginal[b, j] += copies * value
                index += 1


@kernel(
    overloads="i64, i64, i64[2]:ro, f64[5], f64[1], f64[1]:ro, f64[4], f64[4], i64, f64[2], f64[1], f64[1], b[1]",
    cache=True, error_model="numpy", nogil=True,
)
def _forward_block(block, lanes, panel, et, pi, rates, pt, wt, slot, filtered, scale, ll, alive):
    """Scaled forward pass of the first ``lanes`` samples of one lane block.

    Writes the triangular predicted priors P_t to pt[slot] and the common
    row/column marginal of the filtered F_t to wt[slot], site t at index
    t % (their site length): a fit keeps every site, a score keeps one prior
    and the two latest marginals (the recursion reads only the previous one).
    Each stored off-diagonal entry represents one ordered state, not their
    combined mass; normalizers count it twice. The two homologues share
    priors and unphased emissions, so their messages remain symmetric. A
    sample stops adding to its likelihood at its first non-positive scale
    (likelihood -inf); the E-step refuses such a fit, so the rest of that
    lane's trajectory is never read.
    """
    length, s = et.shape[1], len(pi)
    k = s - 1
    prior_period, row_period = pt.shape[1], wt.shape[1]
    inverse = np.empty_like(scale)
    for j in range(lanes):
        ll[j] = 0.0
        alive[j] = True
    for site in range(length):
        ps, ws, wp = site % prior_period, site % row_period, (site - 1) % row_period
        rate = rates[site - 1] if site else 0.0
        # Hoisted products keep their operands and order: stay*stay*x is
        # (stay*stay)*x and rate*rate*pi[a]*pi[b] is ((rate*rate)*pi[a])*pi[b].
        ss, sr, rr = redraw_coefficients(rate)
        for j in range(lanes):
            scale[j] = 0.0
        index = 0
        for a in range(s):
            ha = panel[a, site] if a < k else 2
            for b in range(a, s):
                hb = panel[b, site] if b < k else 2
                if site:
                    pa, pb = pi[a], pi[b]
                    c3 = rr * pa * pb
                    if a == b:
                        for j in range(lanes):
                            predicted = redraw_forward_cell(
                                filtered[index, j], wt[slot, wp, a, j], wt[slot, wp, b, j], pa, pb, ss, sr, c3
                            )
                            pt[slot, ps, index, j] = predicted
                            value = predicted * et[block, site, ha, hb, j]
                            filtered[index, j] = value
                            scale[j] += value
                    else:
                        for j in range(lanes):
                            predicted = redraw_forward_cell(
                                filtered[index, j], wt[slot, wp, a, j], wt[slot, wp, b, j], pa, pb, ss, sr, c3
                            )
                            pt[slot, ps, index, j] = predicted
                            value = predicted * et[block, site, ha, hb, j]
                            filtered[index, j] = value
                            scale[j] += 2.0 * value
                else:
                    predicted = pi[a] * pi[b]
                    if a == b:
                        for j in range(lanes):
                            pt[slot, ps, index, j] = predicted
                            value = predicted * et[block, site, ha, hb, j]
                            filtered[index, j] = value
                            scale[j] += value
                    else:
                        for j in range(lanes):
                            pt[slot, ps, index, j] = predicted
                            value = predicted * et[block, site, ha, hb, j]
                            filtered[index, j] = value
                            scale[j] += 2.0 * value
                index += 1
        for j in range(lanes):
            if alive[j]:
                if scale[j] <= 0:
                    ll[j] = -np.inf
                    alive[j] = False
                else:
                    ll[j] += np.log(scale[j])
        regular = _reciprocals(scale, inverse, lanes)
        _normalise_pairs(filtered, scale, inverse, np.bool_(regular), filtered, wt[slot, ws], s, lanes, 1.0)


@kernel(
    overloads="i64[2]:ro, f64[5], f64[1], f64[1]:ro, i64, i64",
    cache=True, parallel=True, error_model="numpy", nogil=True,
)
def _score_lanes_kernel(panel, et, pi, rates, n, workers):
    """Per-sample log likelihoods without trajectories: the same forward
    recursion, each worker keeping one prior and two row marginals."""
    blocks, width = et.shape[0], et.shape[4]
    s = len(pi)
    pairs = s * (s + 1) // 2
    likelihoods = np.empty(n)
    for wi in prange(workers):
        worker = np.int64(wi)
        filtered = np.empty((pairs, width))
        scale, ll = np.empty(width), np.empty(width)
        alive = np.empty(width, dtype=np.bool_)
        pt, wt = np.empty((1, 1, pairs, width)), np.empty((1, 2, s, width))
        for block in range(worker, blocks, workers):
            lanes = min(width, n - block * width)
            _forward_block(block, lanes, panel, et, pi, rates, pt, wt, np.int64(0), filtered, scale, ll, alive)
            for j in range(lanes):
                likelihoods[block * width + j] = ll[j]
    return likelihoods


def _score_lanes(panel, et, pi, rates, n, workers):
    """Per-sample log likelihoods without trajectories."""
    return _score_lanes_kernel(ro_view(panel), et, pi, ro_view(rates), n, workers)


@kernel(
    overloads=(
        "i64*3, i64[2]:ro, f64[5], f64[5], f64[4], b[3], f64[1], f64[1]:ro,"
        " f64[4], f64[4], i64, b, f64[3], f64[2], f64[4], f64[3], f64[2], f64[2], (f64[2]*16, f64[1])"
    ),
    cache=True, error_model="numpy", nogil=True,
)
def _backward_block(
    block,
    slot,
    lanes,
    panel,
    et,
    rt,
    st,
    ot,
    pi,
    rates,
    pt,
    wt,
    level,
    direct,
    gains,
    occupancy,
    lane_gains,
    lane_occupancy,
    initial,
    destinations,
    work,
):
    """Backward pass of the first ``lanes`` samples of lane block ``block`` over
    their forward trajectories in pt[slot] and wt[slot].

    Both homologues have the same copying prior/transition and genotype
    emissions are unordered, so all messages are symmetric even when the
    founder frequencies are unequal: each unordered cell is evaluated once,
    and the backward messages, weights, masses, posteriors and futures are
    kept as upper triangles. A sample's flip gains (observed sites only) and
    copy occupancy go, with ``direct``, into the totals ``gains`` and
    ``occupancy`` in lane (= sample) order; otherwise into
    ``lane_gains[2, k, L, lane]`` and ``lane_occupancy[s, L, lane]`` (+0, or an
    exact ratio of 1, where a sample adds nothing) for an ordered combine. ``initial[a, lane]`` and
    ``destinations[a, lane]`` receive each sample's initial copies and its
    redraw destinations summed over sites. ``work`` holds the scratch arrays. ``level``: COUNTS
    (initial copies and destinations only), FLIPS (+ flip gains in gains[0] and occupancy) or
    EXACT (+ each sample's exact one-bit likelihood ratio, chained into gains[1] and gains[2] by
    _chain; lane_gains[1] holds the ratios); a lower level computes its statistics exactly as a
    higher one does.
    """
    (
        backward,
        weights,
        mass,
        posterior,
        future,
        row,
        redraw,
        previous,
        copies,
        outside,
        qgain,
        alt,
        vec,
        tl_diag,
        br_diag,
        cross,
        quotient,
    ) = work
    full_statistics = level >= FLIPS
    exact = level >= EXACT
    length, k = et.shape[1], len(panel)
    s = k + 1
    pairs = s * (s + 1) // 2
    for a in range(s):
        for j in range(lanes):
            initial[a, j] = 0.0
            destinations[a, j] = 0.0
    for index in range(pairs):
        for j in range(lanes):
            backward[index, j] = 1.0
    # Defined before the site loop; every use at site > 0 follows the
    # assignment for that site.
    rate, stay = 0.0, 1.0
    for site in range(length - 1, -1, -1):
        # vec rows: 0 denominator, 1 total, 2 maximum, 3 left, 4 right, 5 inverse.
        for j in range(lanes):
            vec[0, j] = 0.0
        if site:
            rate = rates[site - 1]
            stay = 1.0 - rate
            for b in range(s):
                c = rate * pi[b]
                for j in range(lanes):
                    previous[b, j] = stay * wt[slot, site - 1, b, j] + c
        store_mass = full_statistics or site == 0
        index = 0
        for a in range(s):
            ha = panel[a, site] if a < k else 2
            for b in range(a, s):
                hb = panel[b, site] if b < k else 2
                twice = 1.0 if a == b else 2.0
                if exact:
                    for j in range(lanes):
                        weight = pt[slot, site, index, j] * backward[index, j]
                        value = weight * et[block, site, ha, hb, j]
                        future[index, j] = et[block, site, ha, hb, j] * backward[index, j]
                        weights[index, j] = weight
                        mass[index, j] = value
                        vec[0, j] += value if a == b else twice * value
                elif store_mass:
                    for j in range(lanes):
                        value = pt[slot, site, index, j] * backward[index, j] * et[block, site, ha, hb, j]
                        future[index, j] = et[block, site, ha, hb, j] * backward[index, j]
                        mass[index, j] = value
                        vec[0, j] += value if a == b else twice * value
                else:
                    for j in range(lanes):
                        value = pt[slot, site, index, j] * backward[index, j] * et[block, site, ha, hb, j]
                        future[index, j] = et[block, site, ha, hb, j] * backward[index, j]
                        vec[0, j] += value if a == b else twice * value
                index += 1
        if site:
            # row[r] = sum future * pi[other] and redraw[r] = sum future *
            # previous[other] over the pairs holding r, in sweep order.
            for r in range(s):
                for j in range(lanes):
                    row[r, j] = 0.0
                    redraw[r, j] = 0.0
                for a in range(r):
                    p, pa = _pair(a, r, s), pi[a]
                    for j in range(lanes):
                        row[r, j] += future[p, j] * pa
                        redraw[r, j] += future[p, j] * previous[a, j]
                for b in range(r, s):
                    p, pb = _pair(r, b, s), pi[b]
                    for j in range(lanes):
                        row[r, j] += future[p, j] * pb
                        redraw[r, j] += future[p, j] * previous[b, j]
        regular = _reciprocals(vec[0], vec[5], lanes)
        if store_mass:
            _normalise_pairs(mass, vec[0], vec[5], np.bool_(regular), posterior, copies, s, lanes, 2.0)
            for a in range(s):
                if full_statistics:
                    if direct:
                        total = occupancy[a, site]
                        for j in range(lanes):
                            total += copies[a, j]
                        occupancy[a, site] = total
                    else:
                        for j in range(lanes):
                            lane_occupancy[a, site, j] = copies[a, j]
                if site == 0:
                    for j in range(lanes):
                        initial[a, j] = copies[a, j]
        any_observed = False
        for j in range(lanes):
            any_observed |= ot[block, site, j]
        if full_statistics and not direct:
            # Neutral elements: +0 for the expected gains, a ratio of 1 for the exact chain.
            for a in range(k):
                for j in range(lanes):
                    lane_gains[0, a, site, j] = 0.0
                    lane_gains[1, a, site, j] = 1.0
        if full_statistics and not exact and any_observed:
            # FLIPS: the expected complete-emission gains only (as in the EXACT branch below).
            for a in range(k):
                ha = panel[a, site]
                for j in range(lanes):
                    qgain[a, j] = 0.0
                for b in range(s):
                    hb = panel[b, site] if b < k else 2
                    p = _pair(a, b, s)
                    if a == b:
                        for j in range(lanes):
                            prob, q = posterior[p, j], qgain[a, j]
                            qgain[a, j] = q + prob * st[block, site, ha, j] if prob > 0 else q
                    else:
                        for j in range(lanes):
                            prob, q = 2.0 * posterior[p, j], qgain[a, j]
                            qgain[a, j] = q + prob * rt[block, site, ha, hb, j] if prob > 0 else q
                if direct:
                    g0 = gains[0, a, site]
                    for j in range(lanes):
                        if ot[block, site, j]:
                            g0 += qgain[a, j]
                    gains[0, a, site] = g0
                else:
                    for j in range(lanes):
                        if ot[block, site, j]:
                            lane_gains[0, a, site, j] = qgain[a, j]
        if exact and any_observed:
            # Carrier-excluded mass outside[a] from strictly nonnegative O(S*W) quadrant sums
            # (vectorized lane form of _outside_sym_into), avoiding subtraction cancellation.
            for j in range(lanes):
                tl_diag[0, j] = 0.0
            diag = 0
            for a in range(s):
                for j in range(lanes):
                    vec[3, j] = 0.0
                idx = a
                step = s - 1
                for _ in range(a):
                    for j in range(lanes):
                        vec[3, j] += mass[idx, j]
                    idx += step
                    step -= 1
                for j in range(lanes):
                    tl_diag[a + 1, j] = tl_diag[a, j] + mass[diag, j] + 2.0 * vec[3, j]
                diag += s - a
            for j in range(lanes):
                br_diag[s, j] = 0.0
            diag = pairs
            for a in range(s - 1, -1, -1):
                span = s - a
                diag -= span
                for j in range(lanes):
                    vec[3, j] = 0.0
                for off in range(1, span):
                    for j in range(lanes):
                        vec[3, j] += mass[diag + off, j]
                for j in range(lanes):
                    br_diag[a, j] = br_diag[a + 1, j] + mass[diag, j] + 2.0 * vec[3, j]
            for a in range(s):
                for j in range(lanes):
                    cross[a, j] = 0.0
            base = 0
            for i in range(s - 2):
                for j in range(lanes):
                    vec[4, j] = 0.0
                for c in range(s - 1, i + 1, -1):
                    p = base + (c - i)
                    for j in range(lanes):
                        vec[4, j] += mass[p, j]
                        cross[c - 1, j] += vec[4, j]
                base += s - i
            for a in range(s):
                for j in range(lanes):
                    outside[a, j] = tl_diag[a, j] + 2.0 * cross[a, j] + br_diag[a + 1, j]
            for a in range(k):
                ha = panel[a, site]
                for j in range(lanes):
                    qgain[a, j] = 0.0
                    alt[a, j] = 0.0
                for b in range(s):
                    hb = panel[b, site] if b < k else 2
                    p = _pair(a, b, s)
                    if a == b:
                        for j in range(lanes):
                            alt[a, j] += weights[p, j] * et[block, site, 1 - ha, 1 - ha, j]
                        for j in range(lanes):
                            prob, q = posterior[p, j], qgain[a, j]
                            qgain[a, j] = q + prob * st[block, site, ha, j] if prob > 0 else q
                    else:
                        for j in range(lanes):
                            weight = 2.0 * weights[p, j]
                            alt[a, j] += weight * et[block, site, 1 - ha, hb, j]
                        for j in range(lanes):
                            prob, q = 2.0 * posterior[p, j], qgain[a, j]
                            qgain[a, j] = q + prob * rt[block, site, ha, hb, j] if prob > 0 else q
                # The exact flip likelihood ratio (outside + alt) / denominator of every lane; the observed samples'
                # ratios join the founder-site's running product (_chain) in ascending sample order,
                # requiring one log per founder-site rather than per sample.
                for j in range(lanes):
                    quotient[j] = (outside[a, j] + alt[a, j]) / vec[0, j]
                if direct:
                    g0, g1, chain = gains[0, a, site], gains[1, a, site], gains[2, a, site]
                    for j in range(lanes):
                        if ot[block, site, j]:
                            g0 += qgain[a, j]
                            chain, g1 = _chain(chain, g1, quotient[j])
                    gains[0, a, site], gains[1, a, site], gains[2, a, site] = g0, g1, chain
                else:
                    for j in range(lanes):
                        if ot[block, site, j]:
                            lane_gains[0, a, site, j] = qgain[a, j]
                            lane_gains[1, a, site, j] = quotient[j]
        if site > 0:
            for j in range(lanes):
                vec[1, j] = 0.0
            if regular:
                for a in range(s):
                    c, pa = 2.0 * rate * pi[a], pi[a]
                    for j in range(lanes):
                        destinations[a, j] += c * redraw[a, j] * vec[5, j]
                        vec[1, j] += pa * row[a, j]
            else:
                for a in range(s):
                    c, pa = 2.0 * rate * pi[a], pi[a]
                    for j in range(lanes):
                        destinations[a, j] += (
                            c * redraw[a, j] * vec[5, j]
                            if vec[0, j] >= np.finfo(np.float64).tiny
                            else c * redraw[a, j] / vec[0, j]
                        )
                        vec[1, j] += pa * row[a, j]
            ss, sr, rr = redraw_coefficients(rate)
            for j in range(lanes):
                vec[2, j] = 0.0
            index = 0
            for a in range(s):
                for b in range(a, s):
                    for j in range(lanes):
                        value = redraw_backward_cell(future[index, j], row[a, j], row[b, j], ss, sr, rr * vec[1, j])
                        backward[index, j] = value
                        # numba's max(largest, value), a select.
                        largest = vec[2, j]
                        vec[2, j] = value if value > largest else largest
                    index += 1
            if _reciprocals(vec[2], vec[5], lanes):
                for index in range(pairs):
                    for j in range(lanes):
                        backward[index, j] *= vec[5, j]
            else:
                for index in range(pairs):
                    for j in range(lanes):
                        largest = vec[2, j]
                        if largest >= np.finfo(np.float64).tiny:
                            backward[index, j] *= vec[5, j]
                        elif largest > 0:
                            backward[index, j] /= largest


@kernel(overloads="f64[3]", cache=True, nogil=True)
def _join_chains(gains):
    """Exact gains = log total + log(running product), in gains[1] (the chain of _chain)."""
    for a in range(gains.shape[1]):
        for site in range(gains.shape[2]):
            gains[1, a, site] += np.log(gains[2, a, site])


@kernel(overloads="i64, i64", cache=True, nogil=True)
def _backward_work(s, width):
    """Scratch arrays of one _backward_block call: O(S**2 * width) pair triangles + O(S * width) quadrant buffers."""
    pairs = s * (s + 1) // 2
    return (
        np.empty((pairs, width)),
        np.empty((pairs, width)),
        np.empty((pairs, width)),
        np.empty((pairs, width)),
        np.empty((pairs, width)),
        np.empty((s, width)),
        np.empty((s, width)),
        np.empty((s, width)),
        np.empty((s, width)),
        np.empty((s, width)),
        np.empty((s, width)),
        np.empty((s, width)),
        np.empty((6, width)),
        np.empty((s + 1, width)),
        np.empty((s + 1, width)),
        np.empty((s, width)),
        np.empty(width),
    )


@kernel(
    overloads=(
        "i64*6, i64[2]:ro, f64[5], f64[5], f64[4], b[3], f64[1], f64[1]:ro,"
        " f64[4], f64[4], i64, f64[1], f64[3], f64[2], f64[5], f64[4], f64[3], f64[3]"
    ),
    cache=True, error_model="numpy", nogil=True,
)
def _evaluate_wave_slot(
    slot,
    first,
    width,
    n,
    pairs,
    s,
    panel,
    et,
    rt,
    st,
    ot,
    pi,
    rates,
    pt,
    wt,
    level,
    likelihoods,
    gains,
    occupancy,
    lane_gains,
    lane_occupancy,
    lane_initial,
    lane_destinations,
):
    """Run forward + backward pass for one lane-block slot in ``_evaluate_lanes_kernel``."""
    block = first + slot
    lanes = min(width, n - block * width)
    filtered = np.empty((pairs, width))
    scale, ll = np.empty(width), np.empty(width)
    alive = np.empty(width, dtype=np.bool_)
    _forward_block(block, lanes, panel, et, pi, rates, pt, wt, slot, filtered, scale, ll, alive)
    for j in range(lanes):
        likelihoods[block * width + j] = ll[j]
    work = _backward_work(s, width)
    _backward_block(
        block,
        slot,
        lanes,
        panel,
        et,
        rt,
        st,
        ot,
        pi,
        rates,
        pt,
        wt,
        level,
        np.bool_(False),
        gains,
        occupancy,
        lane_gains[slot],
        lane_occupancy[slot],
        lane_initial[slot],
        lane_destinations[slot],
        work,
    )


@kernel(overloads="i64*7, f64[3], f64[5]", cache=True, error_model="numpy", nogil=True)
def _combine_wave_gains_row(a, length, count, width, first, n, level, gains, lane_gains):
    """Fixed-order gain combine for founder row ``a`` across one parallel wave."""
    for site in range(length):
        g0, g1, chain = gains[0, a, site], gains[1, a, site], gains[2, a, site]
        for slot in range(count):
            lanes = min(width, n - (first + slot) * width)
            for j in range(lanes):
                g0 += lane_gains[slot, 0, a, site, j]
            if level >= EXACT:
                # A ratio of 1 (no observation) leaves the chain exactly as the direct path skips it.
                for j in range(lanes):
                    chain, g1 = _chain(chain, g1, lane_gains[slot, 1, a, site, j])
        gains[0, a, site], gains[1, a, site], gains[2, a, site] = g0, g1, chain


@kernel(overloads="i64*6, f64[2], f64[4]", cache=True, error_model="numpy", nogil=True)
def _combine_wave_occupancy_row(a, length, count, width, first, n, occupancy, lane_occupancy):
    """Fixed-order occupancy combine for state row ``a`` across one parallel wave."""
    for site in range(length):
        total = occupancy[a, site]
        for slot in range(count):
            lanes = min(width, n - (first + slot) * width)
            for j in range(lanes):
                total += lane_occupancy[slot, a, site, j]
        occupancy[a, site] = total


@kernel(
    overloads="i64[2]:ro, f64[5], f64[5], f64[4], b[3], f64[1], f64[1]:ro, f64[4], f64[4], i64*3",
    cache=True, parallel=True, error_model="numpy", nogil=True,
)
def _evaluate_lanes_kernel(panel, et, rt, st, ot, pi, rates, pt, wt, level, n, workers):
    """Per-sample log likelihoods and the sufficient statistics at ``level``, each lane block's
    forward pass followed at once by its backward pass over the trajectory just stored in its
    worker's slot of pt / wt (``workers`` slots, not one per lane block).

    Totals add the samples in ascending order: with one worker the blocks run in order and add
    their lanes to the totals directly; otherwise waves of ``workers`` blocks run in parallel and
    store per-lane statistics, and every total element then adds the wave's lanes one by one in
    sample order. Every sum is therefore the same sequential chain over samples 0..N-1 for any
    thread count: a sample's +0 at an unobserved site adds nothing, as the totals start at +0 and
    so never hold -0. The statistics of a sample with likelihood -inf are meaningless; callers
    refuse such a panel.
    """
    full_statistics = level >= FLIPS
    blocks, length, width = et.shape[0], et.shape[1], et.shape[4]
    k = len(panel)
    s = k + 1
    pairs = s * (s + 1) // 2
    likelihoods = np.empty(n)
    # gains[0]: expected complete-emission gains; gains[1] and gains[2]: the exact chain's log total and running
    # product (_chain), joined into the exact gains after the last sample.
    gains = np.zeros((3, k, length))
    gains[2] = 1.0
    occupancy = np.zeros((s, length))
    initial = np.zeros(s)
    destinations = np.zeros(s)
    if workers <= 1:
        filtered = np.empty((pairs, width))
        scale, ll = np.empty(width), np.empty(width)
        alive = np.empty(width, dtype=np.bool_)
        work = _backward_work(s, width)
        lane_initial, lane_destinations = np.empty((s, width)), np.empty((s, width))
        no_gains, no_occupancy = np.empty((2, k, 0, 0)), np.empty((s, 0, 0))
        for block in range(blocks):
            lanes = min(width, n - block * width)
            _forward_block(block, lanes, panel, et, pi, rates, pt, wt, np.int64(0), filtered, scale, ll, alive)
            for j in range(lanes):
                likelihoods[block * width + j] = ll[j]
            _backward_block(
                block,
                np.int64(0),
                lanes,
                panel,
                et,
                rt,
                st,
                ot,
                pi,
                rates,
                pt,
                wt,
                level,
                np.bool_(True),
                gains,
                occupancy,
                no_gains,
                no_occupancy,
                lane_initial,
                lane_destinations,
                work,
            )
            for j in range(lanes):
                for a in range(s):
                    initial[a] += lane_initial[a, j]
                    destinations[a] += lane_destinations[a, j]
        if level >= EXACT:
            _join_chains(gains)
        return likelihoods, gains, occupancy, initial, destinations
    wave = min(workers, blocks)
    lane_gains = np.empty((wave, 2, k, length if full_statistics else 0, width))
    lane_occupancy = np.empty((wave, s, length if full_statistics else 0, width))
    lane_initial = np.empty((wave, s, width))
    lane_destinations = np.empty((wave, s, width))
    for first in range(0, blocks, wave):
        count = min(wave, blocks - first)
        for slot_index in prange(count):
            _evaluate_wave_slot(
                np.int64(slot_index),
                np.int64(first),
                width,
                n,
                pairs,
                s,
                panel,
                et,
                rt,
                st,
                ot,
                pi,
                rates,
                pt,
                wt,
                level,
                likelihoods,
                gains,
                occupancy,
                lane_gains,
                lane_occupancy,
                lane_initial,
                lane_destinations,
            )
        # Fixed-order combine: each element adds this wave's lanes in sample order; the founder rows
        # only distribute elements over threads.
        if full_statistics:
            for a_index in prange(k):
                _combine_wave_gains_row(
                    np.int64(a_index), length, count, width, np.int64(first), n, level, gains, lane_gains
                )
            for a_index in prange(s):
                _combine_wave_occupancy_row(
                    np.int64(a_index), length, count, width, np.int64(first), n, occupancy, lane_occupancy
                )
        for slot in range(count):
            lanes = min(width, n - (first + slot) * width)
            for j in range(lanes):
                for a in range(s):
                    initial[a] += lane_initial[slot, a, j]
                    destinations[a] += lane_destinations[slot, a, j]
    if level >= EXACT:
        _join_chains(gains)
    return likelihoods, gains, occupancy, initial, destinations


def _evaluate_lanes(panel, et, rt, st, ot, pi, rates, pt, wt, level, n, workers):
    """Per-sample log likelihoods and sufficient statistics at ``level``."""
    return _evaluate_lanes_kernel(ro_view(panel), et, rt, st, ot, pi, ro_view(rates), pt, wt, level, n, workers)


@kernel(overloads="f64[1], f64[1], f64, f64[1], f64[1]", cache=True, nogil=True)
def _predict_sym_into(filtered, pi, rate, row, out):
    """Upper-triangle symmetric prediction step: filtered and out hold packed (a <= b) entries."""
    s = len(pi)
    row[:] = 0.0
    p = 0
    for a in range(s):
        row[a] += filtered[p]
        p += 1
        for b in range(a + 1, s):
            v = filtered[p]
            row[a] += v
            row[b] += v
            p += 1
    ss, sr, rr = redraw_coefficients(rate)
    p = 0
    for a in range(s):
        pa = pi[a]
        ra = row[a]
        for b in range(a, s):
            pb = pi[b]
            out[p] = redraw_forward_cell(filtered[p], ra, row[b], pa, pb, ss, sr, rr * pa * pb)
            p += 1


@kernel(overloads="f64[1], f64[1], f64, f64[1], f64[1]", cache=True, nogil=True)
def _backward_sym_into(weighted_future, pi, rate, row, out):
    """Upper-triangle symmetric backward step with max normalisation."""
    s = len(pi)
    row[:] = 0.0
    total = 0.0
    p = 0
    for a in range(s):
        pa = pi[a]
        v = weighted_future[p]
        row[a] += v * pa
        total += pa * v * pa
        p += 1
        for b in range(a + 1, s):
            pb = pi[b]
            v = weighted_future[p]
            row[a] += v * pb
            row[b] += v * pa
            total += 2.0 * pa * v * pb
            p += 1
    ss, sr, rr = redraw_coefficients(rate)
    rr_total = rr * total
    maximum = 0.0
    p = 0
    for a in range(s):
        ra = row[a]
        for b in range(a, s):
            val = redraw_backward_cell(weighted_future[p], ra, row[b], ss, sr, rr_total)
            out[p] = val
            if val > maximum:
                maximum = val
            p += 1
    if maximum > 0.0:
        for p in range(len(out)):
            out[p] /= maximum


@kernel(
    overloads="i64[2]:ro, f64[2]:ro, b[1]:ro, f64[1], f64[1]:ro, f64[2], f64[1]*3",
    cache=True, nogil=True,
)
def _forward_sym_into(panel, gl, observed, pi, rates, history, filtered, prior, row):
    """Scaled upper-triangle symmetric forward pass storing predicted prior upper triangles in history."""
    length, s = len(gl), len(pi)
    k = len(panel)
    n_tri = len(filtered)
    p = 0
    for a in range(s):
        pa = pi[a]
        for b in range(a, s):
            prior[p] = pa * pi[b]
            p += 1
    log_likelihood = 0.0
    for site in range(length):
        if site:
            _predict_sym_into(filtered, pi, rates[site - 1], row, prior)
        for p in range(n_tri):
            history[site, p] = prior[p]
        if observed[site]:
            g0 = gl[site, 0]
            g1 = gl[site, 1]
            g2 = gl[site, 2]
            m0 = gl[site, 3]
            m1 = gl[site, 4]
            ww = gl[site, 5]
            scale = 0.0
            p = 0
            for a in range(k):
                ha = panel[a, site]
                if ha:
                    e_self = g2
                    e_zero = g1
                    e_one = g2
                    e_unk = m1
                else:
                    e_self = g0
                    e_zero = g0
                    e_one = g1
                    e_unk = m0
                v = prior[p] * e_self
                filtered[p] = v
                scale += v
                p += 1
                for b in range(a + 1, k):
                    v = prior[p] * (e_one if panel[b, site] else e_zero)
                    filtered[p] = v
                    scale += 2.0 * v
                    p += 1
                v = prior[p] * e_unk
                filtered[p] = v
                scale += 2.0 * v
                p += 1
            v = prior[p] * ww
            filtered[p] = v
            scale += v
            if scale <= 0.0:
                return -np.inf
            log_likelihood += np.log(scale)
            if scale >= np.finfo(np.float64).tiny:
                inv_scale = 1.0 / scale
                for p in range(n_tri):
                    filtered[p] *= inv_scale
            else:
                for p in range(n_tri):
                    filtered[p] /= scale
        else:
            # Unobserved emission is identically 1; prior already sums to 1 up to rounding.
            scale = 0.0
            p = 0
            for a in range(s):
                v = prior[p]
                filtered[p] = v
                scale += v
                p += 1
                for b in range(a + 1, s):
                    v = prior[p]
                    filtered[p] = v
                    scale += 2.0 * v
                    p += 1
            if scale <= 0.0:
                return -np.inf
            if abs(scale - 1.0) > 1e-12:
                log_likelihood += np.log(scale)
                inv_scale = 1.0 / scale
                for p in range(n_tri):
                    filtered[p] *= inv_scale
    return log_likelihood


@kernel(overloads="f64[1], i64, f64[1]*4", cache=True, nogil=True)
def _outside_sym_into(mass, s, tl_diag, br_diag, cross, out):
    """Strictly nonnegative symmetric quadrant sums on packed upper-triangle ``mass`` using O(S) scratch."""
    tl_diag[0] = 0.0
    diag = 0
    for a in range(s):
        col_sum = 0.0
        idx = a
        step = s - 1
        for _ in range(a):
            col_sum += mass[idx]
            idx += step
            step -= 1
        tl_diag[a + 1] = tl_diag[a] + mass[diag] + 2.0 * col_sum
        diag += s - a
    br_diag[s] = 0.0
    diag = (s * (s + 1)) // 2
    for a in range(s - 1, -1, -1):
        span = s - a
        diag -= span
        row_sum = 0.0
        for j in range(1, span):
            row_sum += mass[diag + j]
        br_diag[a] = br_diag[a + 1] + mass[diag] + 2.0 * row_sum
    for a in range(s):
        cross[a] = 0.0
    base = 0
    for i in range(s - 2):
        suff = 0.0
        for j in range(s - 1, i + 1, -1):
            suff += mass[base + (j - i)]
            cross[j - 1] += suff
        base += s - i
    for a in range(s):
        out[a] = tl_diag[a] + 2.0 * cross[a] + br_diag[a + 1]


@kernel(overloads="f64[3]:ro, b[2]:ro", cache=True, parallel=True, nogil=True)
def _emission_tables_kernel(gl, observed):
    """(N, L, 3, 3) emission of every allele pair (0, 1, 2 = unknown copy) per sample and site;
    1 at unobserved cells."""
    n, length = observed.shape
    output = np.empty((n, length, 3, 3))
    for sample in prange(n):
        for site in range(length):
            for a in range(3):
                for b in range(3):
                    output[sample, site, a, b] = (
                        _emission(a if a < 2 else -1, b if b < 2 else -1, gl[sample, site])
                        if observed[sample, site]
                        else 1.0
                    )
    return output


def _emission_tables(gl, observed):
    """(N, L, 3, 3) emission of every allele pair (0, 1, 2 = unknown copy) per sample and site."""
    return _emission_tables_kernel(ro_view(gl), ro_view(observed))


@kernel(overloads="f64[4]:ro, b[2]:ro", cache=True, nogil=True)
def _ratio_tables_kernel(emissions, observed):
    """Data-only Q log ratios of a one-allele flip: ratios[s, l, h, partner] (partner 0, 1 or
    unknown) and self_ratios[s, l, h] (both copies flipped)."""
    n, length = observed.shape
    ratios = np.zeros((n, length, 2, 3))
    self_ratios = np.zeros((n, length, 2))
    for sample in range(n):
        for site in range(length):
            table = emissions[sample, site]
            if observed[sample, site]:
                for h in range(2):
                    for partner in range(3):
                        if table[h, partner] > 0:
                            ratios[sample, site, h, partner] = _log_ratio(table[1 - h, partner], table[h, partner])
                    if table[h, h] > 0:
                        self_ratios[sample, site, h] = _log_ratio(table[1 - h, 1 - h], table[h, h])
    return ratios, self_ratios


def _ratio_tables(emissions, observed):
    """Data-only Q log ratios of a one-allele flip."""
    return _ratio_tables_kernel(ro_view(emissions), ro_view(observed))


def balanced_width(samples: int, width: int) -> int:
    """The narrowest multiple of LANE_ALIGN (at most ``width``) that lays ``samples`` out in as many lane
    blocks as ``width`` does."""
    blocks = max(1, -(-int(samples) // width))
    share = -(-int(samples) // blocks)
    return min(width, max(LANE_ALIGN, -(-share // LANE_ALIGN) * LANE_ALIGN))


def _augment_likelihoods(likelihoods, law):
    """float64[N, L, 6]: (g0, g1, g2, m0, m1, ww) per cell: the genotype likelihoods, then the cell's likelihood with
    one unexplained copy beside a known allele 0 (m0 = (1 - f) g0 + f g1) or 1 (m1 = (1 - f) g1 + f g2), the copy's
    allele drawn from the cohort (ALT frequency f = q2 + q1 / 2), and with two unexplained copies (ww = the cohort
    genotype law q . g). ``law`` float64[N, L, 2] the cells' homozygote shares (q0, q2) (science.shared.misfit.cohort_law)."""
    q0, q2 = law[..., 0], law[..., 1]
    q1 = np.maximum(0.0, 1.0 - (q0 + q2))
    f = q2 + 0.5 * q1
    g0, g1, g2 = likelihoods[..., 0], likelihoods[..., 1], likelihoods[..., 2]
    out = np.empty((*likelihoods.shape[:2], 6), dtype=np.float64)
    out[..., :3] = likelihoods
    out[..., 3] = (1.0 - f) * g0 + f * g1
    out[..., 4] = (1.0 - f) * g1 + f * g2
    out[..., 5] = (q0 * g0 + q2 * g2) + q1 * g1
    return out


class PreparedBlock:
    """Data-only tables of one block's copying model, shared by every score and fit of a block
    search: GLs and observation mask at the discovery sites, redraw probabilities between
    adjacent sites, emission tables, and (built on first use) Q log ratios and lane layouts."""

    def __init__(
        self,
        likelihoods: NDArray[np.float64],
        observed: NDArray[np.bool_],
        intervals_morgans: NDArray[np.float64],
        redraw_rate: float,
        unknown_mass: float,
        *,
        cohort: NDArray[np.float64] | None = None,
        threads: int | Callable[[], int] = 1,
        lane_width: int | None = None,
        block_id: str = "",
    ) -> None:
        # ``cohort``: float[N, L, 2] the cells' cohort homozygote shares, the unexplained copy's law
        # (science.shared.misfit); None = the uniform allele law.
        self.block_id = block_id
        # An int, or the caller's live share re-read at each lane boundary (a block that started on one thread
        # beside hundreds of siblings grows as they finish; lane results do not depend on the count).
        self._threads = threads
        self.lane_width = lane_width
        # Borrow the block's already private, neutralised evidence. Freeze our
        # views, preserving the caller's flags; no copying-model kernel writes it.
        law = cohort_law(cohort, np.shape(likelihoods)[:2])
        self.gl = _augment_likelihoods(np.asarray(likelihoods, dtype=np.float64, order="C"), law)
        # The founder prior reads the same law (science.shared.misfit): a row is a haplotype drawn from the cohort.
        # site_frequency float64[L]; prior_log_odds float64[L] = log f - log(1 - f), the gain of an allele 0 -> 1.
        self.site_frequency = site_frequency(law)
        self.prior_log_odds = np.log(self.site_frequency) - np.log1p(-self.site_frequency)
        for array in (self.site_frequency, self.prior_log_odds):
            array.flags.writeable = False
        self.observed = np.asarray(observed, dtype=np.bool_, order="C").view()
        self.unknown_mass = float(unknown_mass)
        self.rates = -np.expm1(-float(redraw_rate) * np.maximum(np.asarray(intervals_morgans, dtype=np.float64), 0.0))
        self.emissions = _emission_tables(self.gl, self.observed)
        for array in (self.gl, self.observed, self.rates, self.emissions):
            array.flags.writeable = False
        self._lane_width = LANE_WIDTH
        self._lane_emissions: NDArray[np.float64] | None = None
        self._fit_lanes: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]] | None = None

    @property
    def threads(self) -> int:
        """This block's threads at this lane boundary."""
        return max(1, int(self._threads() if callable(self._threads) else self._threads))

    @property
    def samples(self) -> int:
        return int(self.observed.shape[0])

    def state_prior(self, frequencies: NDArray[np.float64]) -> NDArray[np.float64]:
        """pi = ((1 - u) f / sum f, u); for K = 0 returns [1.0]."""
        frequencies = np.asarray(frequencies, dtype=np.float64)
        if len(frequencies) == 0:
            return np.array([1.0], dtype=np.float64)
        prior = np.empty(len(frequencies) + 1)
        prior[:-1] = (1 - self.unknown_mass) * (frequencies / frequencies.sum())
        prior[-1] = self.unknown_mass
        return prior

    def lane_emissions(self) -> NDArray[np.float64]:
        width = LANE_WIDTH
        if self.samples > LANE_WIDTH:
            threads = self.threads
            for candidate in (LANE_MIN_WIDTH, LANE_WIDTH // 2):
                if (self.samples + candidate - 1) // candidate <= threads:
                    width = candidate
                    break
        width = balanced_width(self.samples, width) if self.lane_width is None else int(self.lane_width)
        if width != self._lane_width:
            # Retain one layout. Repacking occurs only when the caller crosses
            # a lane-budget boundary, never during a numerical kernel.
            self._lane_width = width
            self._lane_emissions = self._fit_lanes = None
        if self._lane_emissions is None:
            self._lane_emissions = _emission_lanes(self.emissions, width)
        return self._lane_emissions

    def fit_lanes(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
        """(et, rt, st, ot) lane layouts of emissions, Q log ratios and the observed mask."""
        emissions = self.lane_emissions()
        if self._fit_lanes is None:
            ratios, self_ratios = _ratio_tables(self.emissions, self.observed)
            self._fit_lanes = _ratio_lanes(self.observed, ratios, self_ratios, self._lane_width)
        return (emissions, *self._fit_lanes)


def log_likelihood(panel: NDArray[np.int64], frequencies: NDArray[np.float64], prepared: PreparedBlock) -> float:
    """Forward log likelihood of a panel (no trajectories kept)."""
    et = prepared.lane_emissions()
    workers = min(len(et), prepared.threads)
    with bounded_team(workers):
        values = _score_lanes(
            np.ascontiguousarray(panel, dtype=np.int64),
            et,
            prepared.state_prior(frequencies),
            prepared.rates,
            prepared.samples,
            workers,
        )
    return float(values.sum())


class WorkspaceBuffers:
    """Trajectory scratch shared by the sequential evaluations of one block search: one priors /
    row-marginal buffer pair grown to the largest (threads, panel) seen; an evaluation uses a
    prefix view and consumes it before returning, so evaluations of any workspaces can share it
    (one at a time)."""

    def __init__(self) -> None:
        self._priors: NDArray[np.float64] | None = None
        self._rows: NDArray[np.float64] | None = None

    def views(
        self, priors_shape: tuple[int, ...], rows_shape: tuple[int, ...]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        need_priors, need_rows = int(np.prod(priors_shape)), int(np.prod(rows_shape))
        if self._priors is None or self._priors.size < need_priors:
            self._priors = None
            self._priors = np.empty(need_priors)
        if self._rows is None or self._rows.size < need_rows:
            self._rows = None
            self._rows = np.empty(need_rows)
        return (self._priors[:need_priors].reshape(priors_shape), self._rows[:need_rows].reshape(rows_shape))

    def nbytes(self) -> int:
        return sum(0 if array is None else array.nbytes for array in (self._priors, self._rows))


def workspace_bytes(sites: int, founders: int, threads: int = 1) -> int:
    """Plan the full-statistics evaluation at the largest lane width."""
    k, length, workers = int(founders), int(sites), max(1, int(threads))
    s = k + 1
    pairs = s * (s + 1) // 2
    trajectories = length * (pairs + s)
    # Single-worker evaluations add directly to totals. Parallel slots
    # retain their two gain arrays and occupancies until the ordered sum.
    wave = length * (2 * k + s) if workers > 1 else 0
    # Filter, five backward triangles, row scratch, lane totals, scales,
    # likelihoods and live mask, rounded up to float64 slots.
    scratch = 6 * pairs + 12 * s + 12
    totals = (3 * k + s) * length + 2 * s
    return 8 * (workers * LANE_WIDTH * (trajectories + wave + scratch) + totals)


class PathWorkspace:
    """Evaluations of one panel size over a prepared block: ``state`` returns the per-sample log
    likelihood total and the sufficient statistics of (panel, frequencies) at a level (forward and
    backward pass together), cached for the latest (panel, frequencies) at the highest level
    computed (every level computes its statistics identically). ``buffers``: the block search's
    shared trajectory scratch (a private one without)."""

    def __init__(self, k: int, prepared: PreparedBlock, buffers: WorkspaceBuffers | None = None) -> None:
        self.prepared = prepared
        self.lanes = prepared.fit_lanes()
        self.n = prepared.samples
        self.k = int(k)
        self.buffers = WorkspaceBuffers() if buffers is None else buffers
        self.panel: NDArray[np.int64] | None = None
        self.frequencies: NDArray[np.float64] | None = None
        self.cached: PathState | None = None
        self.cached_level = -1

    def _workers(self) -> int:
        """Lane blocks run in parallel; at most one thread per block."""
        return min(len(self.lanes[0]), self.prepared.threads)

    def state(self, panel: NDArray[np.int64], frequencies: NDArray[np.float64], level: int = EXACT) -> PathState:
        """log_likelihood (sum over samples), initial_copy_counts and redraw_destination_counts
        (S) at every level; flip_gains (expected complete-emission gains plus the founder prior's change, K x L),
        data_flip_gains (the emission part alone) and occupancy (S, L) from FLIPS; conditional_flip_gains (exact
        one-bit gains plus the prior's change, K x L) and data_conditional_flip_gains (the exact data gains alone) at
        EXACT."""
        frequencies = np.asarray(frequencies, dtype=np.float64)
        if (
            self.cached is not None
            and self.cached_level >= level
            and np.array_equal(panel, cast(NDArray[np.int64], self.panel))
            and np.array_equal(frequencies, cast(NDArray[np.float64], self.frequencies))
        ):
            return self.cached
        # This prepared block carries an explicit team; cached statistics
        # need no repack when a workspace reuses its latest state.
        self.lanes = self.prepared.fit_lanes()
        et, rt, st, ot = self.lanes
        length, width = et.shape[1], et.shape[4]
        s = self.k + 1
        workers = self._workers()
        priors, rows = self.buffers.views((workers, length, s * (s + 1) // 2, width), (workers, length, s, width))
        pi = self.prepared.state_prior(frequencies)
        with bounded_team(workers):
            likelihoods, gains, occupancy, initial, destinations = _evaluate_lanes(
                panel, et, rt, st, ot, pi, self.prepared.rates, priors, rows, level, self.n, workers
            )
        if np.any(~np.isfinite(likelihoods)):
            raise PathModelInvariantError(
                "zero_panel_likelihood",
                self.prepared,
                panel,
                frequencies,
                {"samples": np.flatnonzero(~np.isfinite(likelihoods)).tolist()},
            )
        # A zero posterior normaliser of a finite-likelihood sample (underflow) leaves NaN or inf
        # in its initial or destination counts and hence in their nonnegative totals.
        if not (np.isfinite(initial).all() and np.isfinite(destinations).all()):
            raise PathModelInvariantError(
                "zero_posterior_normaliser",
                self.prepared,
                panel,
                frequencies,
                {
                    "initial_copy_counts": np.flatnonzero(~np.isfinite(initial)).tolist(),
                    "redraw_destination_counts": np.flatnonzero(~np.isfinite(destinations)).tolist(),
                },
            )
        state: PathState = dict(
            log_likelihood=float(likelihoods.sum()), initial_copy_counts=initial, redraw_destination_counts=destinations
        )
        # A flip's gain includes the founder prior: flipping allele h of a row at site l changes its row code by
        # (1 - 2 h) (log f - log(1 - f)), so an allele the data do not determine moves to the cohort's more frequent one.
        prior = (1.0 - 2.0 * np.asarray(panel, dtype=np.float64)) * self.prepared.prior_log_odds[None, :]
        if level >= FLIPS:
            state.update({"flip_gains": gains[0] + prior, "data_flip_gains": gains[0], "occupancy": occupancy})
        if level >= EXACT:
            state.update({"conditional_flip_gains": gains[1] + prior, "data_conditional_flip_gains": gains[1]})
        self.panel, self.frequencies = np.array(panel, copy=True), frequencies.copy()
        self.cached, self.cached_level = state, level
        return state


# ---------------------------------------------------------------------------------------------
# Release E-step (per-sample full posteriors).
# ---------------------------------------------------------------------------------------------
@kernel(overloads="f64*4", cache=True, nogil=True)
def _unknown_count(none, one, two, band):
    """(count, strict count, gap) of a site's posterior masses of 0, 1 and 2 unknown copies: the
    smallest count whose mass is within ``band`` x the largest mass of it (a larger count must win
    by more than that relative margin); the first maximum (the rule without the band); the relative
    gap between the two largest masses."""
    top = max(none, max(one, two))
    floor = top - band * top
    count = 0
    if none < floor:
        count = 1 if one >= floor else 2
    strict = 0
    if one > none:
        strict = 1
    if two > (one if strict == 1 else none):
        strict = 2
    second = max(min(none, one), min(max(none, one), two))
    return count, strict, (top - second) / top


@kernel(
    overloads=(
        "i64*6, f64*2, b, i64[2]:ro, f64[3]:ro, b[2]:ro, f64[1], f64[1]:ro,"
        " f64[3], i64[3], f64[3]*3, f64[1], i64[1]*2, f64[1], i64[1], f64[3], b[1]"
    ),
    cache=True, nogil=True,
)
def _release_one_sample(
    worker,
    start,
    length,
    k,
    s,
    n_tri,
    favourable_margin,
    count_band,
    keep_gains,
    panel,
    gl,
    observed,
    pi,
    rates,
    gain_rows,
    support_rows,
    mass_rows,
    occupancy_rows,
    forward_buf,
    likelihoods,
    unknown_slots,
    count_band_sites,
    count_gaps,
    band_cells,
    sample_gains,
    zero_normaliser,
):
    """Per-sample forward-backward posterior and release statistics for one batch slot."""
    sample = start + worker
    gain_rows[worker] = 0.0
    support_rows[worker] = 0
    mass_rows[worker] = 0.0
    occupancy_rows[worker] = 0.0
    forward = forward_buf[worker]
    prior_tmp = np.empty(n_tri)
    mass = np.empty(n_tri)
    future = np.empty(n_tri)
    backward = np.ones(n_tri)
    row = np.empty(s)
    row_mass = np.empty(s)
    mass_diag = np.empty(s)
    w_diag = np.empty(k)
    w_zero = np.empty(k)
    w_one = np.empty(k)
    w_unk = np.empty(k)
    outside = np.empty(s)
    tl_diag = np.empty(s + 1)
    br_diag = np.empty(s + 1)
    cross = np.empty(s)
    ll = _forward_sym_into(
        panel, gl[sample], observed[sample], pi, rates, forward, mass, prior_tmp, row
    )
    likelihoods[sample] = ll
    if not np.isfinite(ll):
        return
    slots = 0
    for site in range(length - 1, -1, -1):
        prior = forward[site]
        obs_site = observed[sample, site]
        for a in range(s):
            row_mass[a] = 0.0
        denominator = 0.0
        none_mass = 0.0
        one_mass = 0.0
        g0 = 0.0
        g1 = 0.0
        g2 = 0.0
        m0 = 0.0
        m1 = 0.0
        ww = 0.0
        if obs_site:
            g0 = gl[sample, site, 0]
            g1 = gl[sample, site, 1]
            g2 = gl[sample, site, 2]
            m0 = gl[sample, site, 3]
            m1 = gl[sample, site, 4]
            ww = gl[sample, site, 5]
            for a in range(k):
                w_zero[a] = 0.0
                w_one[a] = 0.0
            p = 0
            for a in range(k):
                ha = panel[a, site]
                if ha:
                    e_self = g2
                    e_zero = g1
                    e_one = g2
                    e_unk = m1
                else:
                    e_self = g0
                    e_zero = g0
                    e_one = g1
                    e_unk = m0
                w = prior[p] * backward[p]
                w_diag[a] = w
                m = w * e_self
                mass[p] = m
                mass_diag[a] = m
                future[p] = e_self * backward[p]
                denominator += m
                row_mass[a] += m
                none_mass += m
                p += 1
                wz_a = 0.0
                wo_a = 0.0
                if ha:
                    for b in range(a + 1, k):
                        hb = panel[b, site]
                        em = e_one if hb else e_zero
                        w = prior[p] * backward[p]
                        if hb:
                            wo_a += w
                        else:
                            wz_a += w
                        w_one[b] += w
                        m = w * em
                        mass[p] = m
                        future[p] = em * backward[p]
                        denominator += 2.0 * m
                        row_mass[a] += m
                        row_mass[b] += m
                        none_mass += 2.0 * m
                        p += 1
                else:
                    for b in range(a + 1, k):
                        hb = panel[b, site]
                        em = e_one if hb else e_zero
                        w = prior[p] * backward[p]
                        if hb:
                            wo_a += w
                        else:
                            wz_a += w
                        w_zero[b] += w
                        m = w * em
                        mass[p] = m
                        future[p] = em * backward[p]
                        denominator += 2.0 * m
                        row_mass[a] += m
                        row_mass[b] += m
                        none_mass += 2.0 * m
                        p += 1
                w_zero[a] += wz_a
                w_one[a] += wo_a
                w = prior[p] * backward[p]
                w_unk[a] = w
                m = w * e_unk
                mass[p] = m
                future[p] = e_unk * backward[p]
                denominator += 2.0 * m
                row_mass[a] += m
                row_mass[k] += m
                one_mass += m
                p += 1
            # a == k (unknown, unknown)
            w = prior[p] * backward[p]
            m = w * ww
            mass[p] = m
            mass_diag[k] = m
            future[p] = ww * backward[p]
            denominator += m
            row_mass[k] += m
        else:
            p = 0
            for a in range(s):
                w = prior[p] * backward[p]
                mass_diag[a] = w
                denominator += w
                row_mass[a] += w
                p += 1
                for b in range(a + 1, s):
                    w = prior[p] * backward[p]
                    denominator += 2.0 * w
                    row_mass[a] += w
                    row_mass[b] += w
                    p += 1
        if not (denominator > 0.0 and np.isfinite(denominator)):
            zero_normaliser[sample] = True
            break
        for a in range(s):
            occupancy_rows[worker, a, site] = (2.0 * row_mass[a]) / denominator
        if obs_site:
            # MAP number of unknown copies under the relative band (_unknown_count).
            none = none_mass / denominator
            one = (2.0 * one_mass) / denominator
            two = mass_diag[k] / denominator
            best, strict, gap = _unknown_count(none, one, two, count_band)
            if best < strict:
                count_band_sites[sample] += 1
            if gap < count_gaps[sample]:
                count_gaps[sample] = gap
            if best > slots:
                slots = best
            _outside_sym_into(mass, s, tl_diag, br_diag, cross, outside)
            for a in range(k):
                carrier = (2.0 * row_mass[a] - mass_diag[a]) / denominator
                if panel[a, site]:
                    alt_mass = w_diag[a] * g0 + 2.0 * (w_zero[a] * g0 + w_one[a] * g1 + w_unk[a] * m0)
                else:
                    alt_mass = w_diag[a] * g2 + 2.0 * (w_zero[a] * g1 + w_one[a] * g2 + w_unk[a] * m1)
                exact_gain = _log_ratio(outside[a] + alt_mass, denominator)
                gain_rows[worker, a, site] = exact_gain
                if exact_gain < -favourable_margin:
                    support_rows[worker, a, site] = 1 if carrier > 0.5 else 0
                    mass_rows[worker, a, site] = carrier
                else:
                    if favourable_margin > 0.0 and exact_gain < 0.0:
                        # Smooth C^1 ramp across exact_gain in [-favourable_margin, 0] eliminates the 0 -> carrier
                        # cliff in carrier_mass while keeping neutral/opposing evidence (exact_gain >= 0) at 0 (D03-37).
                        ug = -exact_gain / favourable_margin
                        mass_rows[worker, a, site] = carrier * (ug * ug * (3.0 - 2.0 * ug))
                    if carrier > 0.5 and exact_gain <= favourable_margin:
                        band_cells[sample] += 1
                if keep_gains and carrier > 0.5:
                    sample_gains[sample, a, site] = exact_gain
        elif favourable_margin < 0.0:
            for a in range(k):
                carrier = (2.0 * row_mass[a] - mass_diag[a]) / denominator
                support_rows[worker, a, site] = 1 if carrier > 0.5 else 0
                mass_rows[worker, a, site] = carrier
        if site > 0:
            if obs_site:
                _backward_sym_into(future, pi, rates[site - 1], row, backward)
            else:
                _backward_sym_into(backward, pi, rates[site - 1], row, future)
                for p in range(n_tri):
                    backward[p] = future[p]
    unknown_slots[sample] = slots


# Resolve half-carrier decisions over the measured probability noise band,
# independently of the MAP unknown-copy reporting band.
_CARRIER_BAND = BlockQuanta.floors().probability


@kernel(overloads="f64, f64, f64", cache=True, inline="always", nogil=True)
def _favourable_credit(carrier, gain, margin):
    """Credit for one counted supporter, tapering on the favourable side of both tests."""
    p = min(1.0, max(0.0, (carrier - 0.5) / _CARRIER_BAND))
    g = min(1.0, max(0.0, (-gain - margin) / margin)) if margin > 0.0 else 1.0
    return p * p * (3.0 - 2.0 * p) * g * g * (3.0 - 2.0 * g)


@kernel(
    overloads="i64[2]:ro, f64[3]:ro, b[2]:ro, f64[1], f64[1]:ro, f64, f64, i64, b",
    cache=True, parallel=True, nogil=True,
)
def _release_samples_kernel(panel, gl, observed, pi, rates, favourable_margin, count_band, batch, keep_gains):
    """Per-sample posteriors for the release, aggregates summed in sample order.

    Returns per-sample log likelihoods; the exact one-bit gains summed over samples (K, L) (log
    of the marginal likelihood ratio of flipping founder a's allele at the site, every other bit
    and pi fixed; 0 at unobserved cells); per founder and site the favourable carriers by count
    (samples whose own exact gain is below -favourable_margin and whose carrier probability,
    the posterior probability that a homologue copies founder a with a homozygous state counted
    once, exceeds 1/2) and by mass (their summed carrier probabilities); copy occupancy summed
    over samples (S, L); per sample the largest MAP unknown-copy count (0, 1, 2) over its
    observed sites, where a larger count must win by more than ``count_band`` relative posterior
    mass (else the smaller count), with per sample the number of observed sites where
    the band took a smaller count than the strict MAP and the smallest relative gap between a
    site's two largest count masses (inf without observed sites); per sample the number of
    observed carrier cells (carrier probability above
    1/2) whose exact gain lies inside the favourable band [-margin, margin] (the
    band around the exact zero of symmetric-evidence cells; not favourable there); and, with
    ``keep_gains`` (diagnostics only), every carrier cell's exact gain (N, K, L; NaN elsewhere),
    else a (1, 1, 1) placeholder.
    """
    n, length, k = len(gl), gl.shape[1], len(panel)
    s = k + 1
    likelihoods = np.empty(n)
    gains = np.zeros((k, length))
    supporters = np.zeros((k, length), dtype=np.int64)
    carrier_mass = np.zeros((k, length))
    credit = np.zeros((k, length))
    occupancy = np.zeros((s, length))
    width = max(1, min(batch, n))
    gain_rows = np.empty((width, k, length))
    support_rows = np.empty((width, k, length), dtype=np.int64)
    mass_rows = np.empty((width, k, length))
    occupancy_rows = np.empty((width, s, length))
    gain_size, occupancy_size = k * length, s * length
    unknown_slots = np.zeros(n, dtype=np.int64)
    count_band_sites = np.zeros(n, dtype=np.int64)
    count_gaps = np.full(n, np.inf)
    band_cells = np.zeros(n, dtype=np.int64)
    zero_normaliser = np.zeros(n, dtype=np.bool_)
    sample_gains = np.full((n, k, length), np.nan) if keep_gains else np.full((1, 1, 1), np.nan)
    n_tri = (s * (s + 1)) // 2
    forward_buf = np.empty((width, length, n_tri))
    for start in range(0, n, width):
        count = min(width, n - start)
        for slot_index in prange(count):
            _release_one_sample(
                np.int64(slot_index),
                np.int64(start),
                length,
                k,
                s,
                n_tri,
                favourable_margin,
                count_band,
                keep_gains,
                panel,
                gl,
                observed,
                pi,
                rates,
                gain_rows,
                support_rows,
                mass_rows,
                occupancy_rows,
                forward_buf,
                likelihoods,
                unknown_slots,
                count_band_sites,
                count_gaps,
                band_cells,
                sample_gains,
                zero_normaliser,
            )
        # Fixed-order combine: each element adds this batch's rows in sample order; tiles only
        # distribute elements over threads.
        gain_matrix = gain_rows.reshape((width, gain_size))
        support_matrix = support_rows.reshape((width, gain_size))
        mass_matrix = mass_rows.reshape((width, gain_size))
        gain_total = gains.reshape(gain_size)
        support_total = supporters.reshape(gain_size)
        mass_total = carrier_mass.reshape(gain_size)
        credit_total = credit.reshape(gain_size)
        for tile in prange((gain_size + COMBINE_TILE - 1) // COMBINE_TILE):
            low = np.int64(tile) * COMBINE_TILE
            high = min(gain_size, low + COMBINE_TILE)
            for row_index in range(count):
                for element in range(low, high):
                    gain_total[element] += gain_matrix[row_index, element]
                    support_total[element] += support_matrix[row_index, element]
                    mass_total[element] += mass_matrix[row_index, element]
                    # A counted cell has its full carrier probability in mass_matrix.
                    if support_matrix[row_index, element]:
                        credit_total[element] += _favourable_credit(
                            mass_matrix[row_index, element], gain_matrix[row_index, element], favourable_margin
                        )
        occupancy_matrix = occupancy_rows.reshape((width, occupancy_size))
        occupancy_total = occupancy.reshape(occupancy_size)
        for tile in prange((occupancy_size + COMBINE_TILE - 1) // COMBINE_TILE):
            low = np.int64(tile) * COMBINE_TILE
            high = min(occupancy_size, low + COMBINE_TILE)
            for row_index in range(count):
                for cell in range(low, high):
                    occupancy_total[cell] += occupancy_matrix[row_index, cell]
    return (
        likelihoods,
        gains,
        supporters,
        carrier_mass,
        credit,
        occupancy,
        unknown_slots,
        count_band_sites,
        count_gaps,
        band_cells,
        sample_gains,
        zero_normaliser,
    )


def _release_samples(panel, gl, observed, pi, rates, favourable_margin, count_band, batch, keep_gains):
    """Per-sample posteriors for the release, aggregates summed in sample order."""
    return _release_samples_kernel(
        ro_view(panel),
        ro_view(gl),
        ro_view(observed),
        pi,
        ro_view(rates),
        favourable_margin,
        count_band,
        batch,
        keep_gains,
    )


def release_statistics(
    panel: NDArray[np.int64],
    frequencies: NDArray[np.float64],
    prepared: PreparedBlock,
    favourable_margin: float,
    unknown_count_band: float,
    keep_gains: bool = False,
) -> ReleaseStatistics:
    """The release E-step of a fitted (panel, frequencies) (see ``_release_samples``):
    conditional_flip_gains (K, L), favourable carriers by count (supporters, int64) and by mass
    (carrier_mass) and their tapered maximum (direct_support) (K, L), occupancy (S, L); has_depth and unknown_slots (2 without depth) per
    sample, the MAP counts under the relative band ``unknown_count_band``, with unknown_band_sites
    (observed sites where the band took a smaller count than the strict MAP, summed over samples)
    and unknown_gaps (per sample the smallest relative gap between a site's two largest count
    masses, inf without depth); band_cells (carrier cells inside the favourable band, summed over
    samples) and, with ``keep_gains``, sample_gains (N, K, L carrier-cell exact gains, NaN
    elsewhere)."""
    workers = min(max(1, prepared.samples), prepared.threads)
    batch = min(RELEASE_SAMPLE_BATCH, max(1, workers))
    with bounded_team(workers):
        (
            likelihoods,
            gains,
            supporters,
            carrier_mass,
            credit,
            occupancy,
            slots,
            count_band_sites,
            count_gaps,
            band,
            sample_gains,
            zero_normaliser,
        ) = _release_samples(
            np.ascontiguousarray(panel, dtype=np.int64),
            prepared.gl,
            prepared.observed,
            prepared.state_prior(frequencies),
            prepared.rates,
            float(favourable_margin),
            float(unknown_count_band),
            batch,
            bool(keep_gains),
        )
    if np.any(~np.isfinite(likelihoods)):
        raise PathModelInvariantError(
            "zero_panel_likelihood",
            prepared,
            panel,
            frequencies,
            {"samples": np.flatnonzero(~np.isfinite(likelihoods)).tolist()},
        )
    if np.any(zero_normaliser):
        raise PathModelInvariantError(
            "zero_posterior_normaliser",
            prepared,
            panel,
            frequencies,
            {"samples": np.flatnonzero(zero_normaliser).tolist()},
        )
    has_depth = prepared.observed.any(axis=1)
    statistics: ReleaseStatistics = dict(
        conditional_flip_gains=gains,
        supporters=supporters,
        carrier_mass=carrier_mass,
        direct_support=np.maximum(credit, carrier_mass, out=credit),
        occupancy=occupancy,
        has_depth=has_depth,
        unknown_slots=np.where(has_depth, slots, 2).astype(np.int8),
        unknown_band_sites=int(count_band_sites.sum()),
        unknown_gaps=count_gaps,
        band_cells=int(band.sum()),
    )
    if keep_gains:
        statistics["sample_gains"] = sample_gains
    return statistics
