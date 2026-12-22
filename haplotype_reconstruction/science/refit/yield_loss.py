"""Simultaneous full-K Quasi-Poisson founder read-yield estimator and loss-only refit (FR10).

Estimates per-founder relative read yield ``rho[f, s]`` in ``[YIELD_RHO_FLOOR, 1.0]`` purely from
total read depth ``DP[n, s] = REF + ALT`` and painted founder labels, using simultaneous K-founder
Poisson EM over multi-scale physical windows ``YIELD_WINDOWS_BP`` with exact across-sample residual
Pearson dispersion ``phi_resid`` and an omnibus Quasi-Poisson F-test (Bonferroni-adjusted across
windows to ``YIELD_F_ALPHA / len(YIELD_WINDOWS_BP)``).

Because total depth ``REF + ALT`` is bit-identical under swapping REF and ALT, the yield estimates,
dispersion, F-statistics, and active-site mask are bit-identical under ``0/1`` swap. Work per site is
strictly ``O(N * YIELD_EM_ITERS + K)`` (linear in ``K``, scaling cleanly to ``K = 30``).

At F-test-active sites not already gated by Front-1A ``site_miss`` (loss, conversion, or misfit), the
loss-only founder refit re-evaluates ONLY depressed-yield founders (``rho < YIELD_LOSS_THRESHOLD``)
under the ordered read-yield observation law (``science.shared.yield_loss``), holding intact founders
fixed at their primary refit alleles.

4.45 M-B16 (``withhold_artefact_alleles``): after the primary refit, the unidentified-cell rule and FR10, every called
founder cell is scored against two read artefacts its depth may not reveal: founder-conditioned allelic dropout
(``H_A1``: the cell's allele flipped, its carriers' heterozygotes dropping the flipped allele at a rate on
``DROPOUT_RATE_GRID``) and a copy gain / collapsed paralog carried on the founder (``H_par``: allele fractions 1/2 on
its homozygous carriers and balance-adjusted 1/3 or 2/3 on its heterozygous carriers). A cell either test supports is
released unknown. Both tests read the reads of the painted carriers only, are exactly invariant under swapping REF
and ALT (with the cohort law and allele balance swapped), founder-row and sample permutations, and cost
O(N * len(DROPOUT_RATE_GRID) + K) per site.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import prange
from numpy.typing import NDArray
from scipy.stats import f as f_dist

from ...core.kernels import bounded_team, kernel
from ..shared.cohort import gather_laws
from ..shared.parameters import RELEASE_LOG_ODDS
from ..shared.observation import misread_ordered, misread_unordered
from ..shared.yield_loss import (
    _BB_LGAMMA_INV_MIN,
    _PROB_FLOOR,
    YIELD_LOG_FLOOR,
    betabinom_log_pq,
    ordered_yield_mixed_logs,
    sample_read_scalars,
)
from .parameters import (
    ARTEFACT_CARRIER_LLR,
    ARTEFACT_SITE_TILE,
    COPY_GAIN_RHO_MIN,
    DROPOUT_HOM_FACTOR,
    DROPOUT_RATE_GRID,
    DROPOUT_ROW_LLR,
    DROPOUT_SITE_ROW_FLOOR,
    DROPOUT_SITE_SUM_LLR,
    PARALOG_GAIN_LLR,
    PARALOG_GAIN_MIN_SUPPORTERS,
    PARALOG_HOM_LLR,
    REFIT_TIE_QUANTUM,
    YIELD_DEPTH_FLOOR,
    YIELD_EM_ITERS,
    YIELD_F_ALPHA,
    YIELD_GAIN_F_ALPHA,
    YIELD_LOSS_THRESHOLD,
    YIELD_MIN_EXPOSURE,
    YIELD_PRIOR_ALPHA,
    YIELD_REF_QUANTILE,
    YIELD_RHO_CEILING,
    YIELD_RHO_FLOOR,
    YIELD_WINDOWS_BP,
)

__all__ = [
    "ComponentYieldEstimate",
    "contig_depth_profile",
    "estimate_component_yields",
    "refit_yield_loss",
    "withhold_artefact_alleles",
]

_INV_TOL = 1e-12
_YIELD_CHUNK_TARGET_BYTES = 128 << 20
_YIELD_REFIT_CHUNK_BYTES = 256 << 20


def _frozen(array: np.ndarray, dtype) -> np.ndarray:
    arr = np.ascontiguousarray(array, dtype=dtype)
    view = arr.view()
    view.flags.writeable = False
    return view


@dataclass(frozen=True)
class ComponentYieldEstimate:
    """Sparse per-component founder read-yield estimates and site-level Quasi-Poisson diagnostics.

    active_sites: ascending int64[A] component-panel column indices passing the Bonferroni F-test.
    rho_loss: float64[K, A] loss-clamped relative founder read yields in [YIELD_RHO_FLOOR, 1.0].
    pval: float64[L] smallest omnibus F-test p-value across windows (1.0 when untested).
    phi: float64[L] across-sample residual Pearson dispersion (>= 1.0) of the selected window.
    f_stat: float64[L] omnibus Quasi-Poisson F-statistic of the selected window.
    gain_sites: ascending int64[G] component-panel column indices passing the relaxed copy-gain F-test
        (YIELD_GAIN_F_ALPHA) with some founder's unclamped rho_norm >= COPY_GAIN_RHO_MIN (4.45 M-B16 arm B2; transient,
        never persisted). None: not computed.
    gain_rho: float64[K, G] unclamped normalized founder read yields in [YIELD_RHO_FLOOR, YIELD_RHO_CEILING] at
        ``gain_sites`` (transient). None: not computed.
    """

    active_sites: NDArray[np.int64]
    rho_loss: NDArray[np.float64]
    pval: NDArray[np.float64]
    phi: NDArray[np.float64]
    f_stat: NDArray[np.float64]
    gain_sites: NDArray[np.int64] | None = None
    gain_rho: NDArray[np.float64] | None = None


@kernel(overloads="i32[3]:ro, b[1]:ro, f64", cache=True, parallel=True, nogil=True)
def _sample_site_depths(counts, excluded, depth_floor):
    """Exact int64 sample mean depths mu[N] and non-excluded per-site total depth site_dp[L_ev].

    Parallel over samples for mu and over sites for site_dp (fixed 0..N-1 summation order: bit-identical
    under 0/1 swap and invariant to thread count).
    """
    n_samples, n_sites, _ = counts.shape
    mu = np.empty(n_samples, dtype=np.float64)
    inv_sites = 1.0 / float(n_sites)
    for n in prange(n_samples):
        total = np.int64(0)
        for s in range(n_sites):
            total += np.int64(counts[n, s, 0]) + np.int64(counts[n, s, 1])
        mean_dp = float(total) * inv_sites
        mu[n] = mean_dp if mean_dp >= depth_floor else depth_floor

    site_dp = np.empty(n_sites, dtype=np.int64)
    for s in prange(n_sites):
        total = np.int64(0)
        for n in range(n_samples):
            if not excluded[n]:
                total += np.int64(counts[n, s, 0]) + np.int64(counts[n, s, 1])
        site_dp[s] = total
    return mu, site_dp


@kernel(overloads="i32[3]:ro, b[1]:ro, i64[1], i64[1], i64", cache=True, parallel=True, nogil=True)
def _accumulate_chunk_depths(counts, excluded, sample_totals, site_dp, offset):
    """Accumulate exact int64 per-sample depth totals and per-site non-excluded depths for a site chunk."""
    n_samples, chunk_sites, _ = counts.shape
    for n in prange(n_samples):
        total = np.int64(0)
        for s in range(chunk_sites):
            total += np.int64(counts[n, s, 0]) + np.int64(counts[n, s, 1])
        sample_totals[n] += total
    for s in prange(chunk_sites):
        total = np.int64(0)
        for n in range(n_samples):
            if not excluded[n]:
                total += np.int64(counts[n, s, 0]) + np.int64(counts[n, s, 1])
        site_dp[offset + s] = total


@kernel(overloads="i32[3]:ro, b[1]:ro, f64", cache=True, parallel=True, nogil=True)
def _sample_site_depths_cached(counts, excluded, depth_floor):
    """Exact int64 sample mean depths mu[N], site_dp[L_ev], and compact int32 total depth[N, L_ev] in one scan."""
    n_samples, n_sites, _ = counts.shape
    mu = np.empty(n_samples, dtype=np.float64)
    depth = np.empty((n_samples, n_sites), dtype=np.int32)
    inv_sites = 1.0 / float(n_sites)
    for n in prange(n_samples):
        total = np.int64(0)
        for s in range(n_sites):
            d = np.int64(counts[n, s, 0]) + np.int64(counts[n, s, 1])
            depth[n, s] = np.int32(d)
            total += d
        mean_dp = float(total) * inv_sites
        mu[n] = mean_dp if mean_dp >= depth_floor else depth_floor

    site_dp = np.empty(n_sites, dtype=np.int64)
    for s in prange(n_sites):
        total = np.int64(0)
        for n in range(n_samples):
            if not excluded[n]:
                total += np.int64(depth[n, s])
        site_dp[s] = total
    return mu, site_dp, depth


@kernel(overloads="i32[3]:ro, b[1]:ro, i64[1], i64[1], i32[2], i64", cache=True, parallel=True, nogil=True)
def _accumulate_chunk_depths_cached(counts, excluded, sample_totals, site_dp, depth_out, offset):
    """Accumulate per-sample/per-site depth totals and fill int32 depth_out[:, offset:offset+chunk] in one scan."""
    n_samples, chunk_sites, _ = counts.shape
    for n in prange(n_samples):
        total = np.int64(0)
        for s in range(chunk_sites):
            d = np.int64(counts[n, s, 0]) + np.int64(counts[n, s, 1])
            depth_out[n, offset + s] = np.int32(d)
            total += d
        sample_totals[n] += total
    for s in prange(chunk_sites):
        total = np.int64(0)
        for n in range(n_samples):
            if not excluded[n]:
                total += np.int64(depth_out[n, offset + s])
        site_dp[offset + s] = total


_DEPTH_CACHE_MAX_BYTES = 128 << 20


def contig_depth_profile(
    counts: np.ndarray,
    excluded: np.ndarray,
    *,
    depth_floor: float = YIELD_DEPTH_FLOOR,
    return_depth: bool = False,
    sample_weights: np.ndarray | None = None,
):
    """Compute contig-wide per-sample mean depths ``mu[N]``, non-excluded site depth sums ``site_dp[L_ev]``,
    and the normalization denominator ``denom = sum_{n not excluded} mu[n]`` directly from int32 counts
    (streaming lazily when ``counts`` is a PairArray so no full [N, L, 2] array is materialised).

    When ``return_depth=True``, returns ``(mu, site_dp, denom, depth)`` where ``depth`` is compact ``int32[N, L_ev]``
    when ``N * L_ev * 4 <= _DEPTH_CACHE_MAX_BYTES`` (fusing the ``contig_depth_profile`` + ``estimate_component_yields``
    counts scan into one pass, A24-16), or ``None`` above the budget.
    """
    excl_a = np.asarray(excluded, dtype=np.bool_)
    n_samples, n_sites = int(counts.shape[0]), int(counts.shape[1])
    if n_samples == 0 or n_sites == 0:
        out = (
            np.full(n_samples, float(depth_floor), dtype=np.float64),
            np.zeros(n_sites, dtype=np.int64),
            0.0,
        )
        return (*out, np.zeros((n_samples, n_sites), dtype=np.int32)) if return_depth else out
    keep_depth = bool(return_depth) and (n_samples * n_sites * 4 <= _DEPTH_CACHE_MAX_BYTES)
    depth_arr: np.ndarray | None = None
    if isinstance(counts, np.ndarray):
        with bounded_team(max(n_samples, n_sites)):
            if keep_depth:
                mu, site_dp, depth_arr = _sample_site_depths_cached(
                    _frozen(counts, np.int32),
                    _frozen(excl_a, np.bool_),
                    float(depth_floor),
                )
            else:
                mu, site_dp = _sample_site_depths(
                    _frozen(counts, np.int32),
                    _frozen(excl_a, np.bool_),
                    float(depth_floor),
                )
    else:
        excl_ro = _frozen(excl_a, np.bool_)
        sample_totals = np.zeros(n_samples, dtype=np.int64)
        site_dp = np.empty(n_sites, dtype=np.int64)
        if keep_depth:
            depth_arr = np.empty((n_samples, n_sites), dtype=np.int32)
        chunk_sites = max(1, min(65536, (32 << 20) // max(1, n_samples * 8)))
        for left in range(0, n_sites, chunk_sites):
            right = min(n_sites, left + chunk_sites)
            cols = np.arange(left, right, dtype=np.int64)
            block = counts.gather(slice(None), cols)
            with bounded_team(max(n_samples, right - left)):
                if depth_arr is not None:
                    _accumulate_chunk_depths_cached(
                        _frozen(block, np.int32), excl_ro, sample_totals, site_dp, depth_arr, np.int64(left)
                    )
                else:
                    _accumulate_chunk_depths(
                        _frozen(block, np.int32), excl_ro, sample_totals, site_dp, np.int64(left)
                    )
        inv_sites = 1.0 / float(n_sites)
        mu = np.maximum(sample_totals.astype(np.float64) * inv_sites, float(depth_floor))
    denom = float(mu[~excl_a].sum()) if np.any(~excl_a) else 0.0
    if sample_weights is not None:
        # Keep the site's exposure and its denominator on the same population
        # as the carrier fit. Revisit only fractional rows, using the cache if present.
        site_dp = site_dp.astype(np.float64)
        for row in np.flatnonzero((~excl_a) & (sample_weights < 1.0)):
            missing = 1.0 - float(sample_weights[row])
            denom -= missing * mu[row]
            for left in range(0, n_sites, 65536):
                right = min(n_sites, left + 65536)
                if depth_arr is not None:
                    depth = depth_arr[row, left:right]
                elif isinstance(counts, np.ndarray):
                    depth = counts[row, left:right].sum(axis=1, dtype=np.int64)
                else:
                    block = counts.gather(slice(row, row + 1), np.arange(left, right))
                    depth = block[0].sum(axis=1, dtype=np.int64)
                site_dp[left:right] -= missing * depth
    if return_depth:
        return mu, site_dp, denom, depth_arr
    return mu, site_dp, denom


@kernel(overloads="f64", cache=True, inline="always", nogil=True)
def _smoothstep_scalar(u):
    """C^1 cubic Hermite step: 0 for u <= 0, 3u^2 - 2u^3 on (0, 1), 1 for u >= 1."""
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * (3.0 - 2.0 * u)


def _smoothstep_arr(u: np.ndarray) -> np.ndarray:
    """Vectorized C^1 cubic Hermite step on [0, 1]."""
    t = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Continuous weighted quantile in ``weights`` (D08-22): smoothly drops zero-weight founders as w -> 0+."""
    w = np.asarray(weights, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    pos = w > 0.0
    if not np.any(pos):
        return float(np.quantile(v, q)) if len(v) else 1.0
    vp = v[pos]
    wp = w[pos]
    if len(vp) == 1:
        return float(vp[0])
    order = np.argsort(vp, kind="mergesort")
    vs = vp[order]
    ws = wp[order]
    total = float(ws.sum())
    if total <= 0.0:
        return float(np.quantile(vs, q))
    cdf = (np.cumsum(ws) - 0.5 * ws) / total
    return float(np.interp(float(q), cdf, vs))


_LAPLACE_SCALE_RATIO = 0.4


@kernel(overloads="i64[1]:ro, i64[1]:ro|f64[1]:ro, f64, i64[1]:ro, i64", cache=True, nogil=True)
def _laplace_site_stats(site_indices, site_dp, denom, positions, half_bp):
    """O(m) exact two-pass variance-matched Laplace kernel exp(-|dx|/(0.4 * half_bp)) site depth stats (D08-22).

    Variance matching: boxcar ``[-half_bp, +half_bp]`` has std ``half_bp / sqrt(3) ≈ 0.577 * half_bp``; Laplace with
    scale ``0.4 * half_bp`` has std ``0.4 * sqrt(2) * half_bp ≈ 0.566 * half_bp`` and places 91.8% of kernel mass
    inside ``±half_bp``, preserving sharp localization on 1-3 kb CNVs while removing all bp-edge cliffs.
    Returns ``(W_C_eff, kish_scale, mean_dp)``, each float64[m]:
    - ``W_C_eff[s] = (S1[s] * kish[s]) / denom`` matches Kish effective Poisson count ``E[W_O_eff] = Var[W_O_eff]``;
    - ``kish_scale[s] = S1[s] / S2[s]`` (1.0 when half_bp <= 0 or S2 <= 0);
    - ``mean_dp[s] = S1[s] / max(N1[s], 1.0)`` is the smooth kernel-weighted mean site depth.
    Exact under 0/1 swap and contig reversal; strictly C^0 continuous in bp ``positions``.
    """
    m = site_indices.shape[0]
    inv_denom = 1.0 / denom
    W_C = np.empty(m, dtype=np.float64)
    kish = np.ones(m, dtype=np.float64)
    mean_dp = np.empty(m, dtype=np.float64)
    if m == 0:
        return W_C, kish, mean_dp
    if half_bp <= 0:
        for s in range(m):
            dp_s = float(site_dp[site_indices[s]])
            W_C[s] = dp_s * inv_denom
            kish[s] = 1.0
            mean_dp[s] = dp_s
        return W_C, kish, mean_dp
    inv_scale = 1.0 / (_LAPLACE_SCALE_RATIO * float(half_bp))
    d1 = np.empty(m, dtype=np.float64)
    d1[0] = 0.0
    for s in range(1, m):
        dx = float(positions[s] - positions[s - 1])
        d1[s] = math.exp(-dx * inv_scale) if dx > 0.0 else 1.0
    f1 = np.empty(m, dtype=np.float64)
    f2 = np.empty(m, dtype=np.float64)
    fn = np.empty(m, dtype=np.float64)
    acc1 = 0.0
    acc2 = 0.0
    accn = 0.0
    for s in range(m):
        dp_s = float(site_dp[site_indices[s]])
        dec = d1[s]
        acc1 = acc1 * dec + dp_s
        acc2 = acc2 * (dec * dec) + dp_s
        accn = accn * dec + 1.0
        f1[s] = acc1
        f2[s] = acc2
        fn[s] = accn
    b1 = 0.0
    b2 = 0.0
    bn = 0.0
    for idx in range(m):
        s = m - 1 - idx
        dp_s = float(site_dp[site_indices[s]])
        if s < m - 1:
            dec = d1[s + 1]
            b1 = b1 * dec + dp_s
            b2 = b2 * (dec * dec) + dp_s
            bn = bn * dec + 1.0
        else:
            b1 = dp_s
            b2 = dp_s
            bn = 1.0
        s1_val = (f1[s] + b1) - dp_s
        s2_val = (f2[s] + b2) - dp_s
        n1_val = (fn[s] + bn) - 1.0
        k_val = (s1_val / s2_val) if s2_val > 0.0 else 1.0
        kish[s] = k_val
        W_C[s] = (s1_val * k_val) * inv_denom
        mean_dp[s] = s1_val / (n1_val if n1_val > 1.0 else 1.0)
    return W_C, kish, mean_dp


@kernel(
    overloads="i32[2]:ro, i64[1]:ro, f64[1]:ro, i64[1]:ro, i64",
    cache=True, parallel=True, nogil=True,
)
def _laplace_dp_from_depth(depth, site_indices, kish, positions, half_bp):
    """Exact O(N * m) Kish-scaled Laplace kernel depth sums W_O[N, m] from int32 depth[N, L_ev] (D08-22)."""
    n_samples = depth.shape[0]
    m = site_indices.shape[0]
    W_O = np.empty((n_samples, m), dtype=np.float64)
    if m == 0 or n_samples == 0:
        return W_O
    if half_bp <= 0:
        for n in prange(n_samples):
            for s in range(m):
                W_O[n, s] = float(depth[n, site_indices[s]])
        return W_O
    inv_scale = 1.0 / (_LAPLACE_SCALE_RATIO * float(half_bp))
    d1 = np.empty(m, dtype=np.float64)
    d1[0] = 0.0
    for s in range(1, m):
        dx = float(positions[s] - positions[s - 1])
        d1[s] = math.exp(-dx * inv_scale) if dx > 0.0 else 1.0
    for n in prange(n_samples):
        fwd = np.empty(m, dtype=np.float64)
        acc = 0.0
        for s in range(m):
            v = float(depth[n, site_indices[s]])
            acc = acc * d1[s] + v
            fwd[s] = acc
        bwd = 0.0
        for idx in range(m):
            s = m - 1 - idx
            v = float(depth[n, site_indices[s]])
            if s < m - 1:
                bwd = bwd * d1[s + 1] + v
            else:
                bwd = v
            W_O[n, s] = ((fwd[s] + bwd) - v) * kish[s]
    return W_O


@kernel(
    overloads="i32[3]:ro, i64[1]:ro, f64[1]:ro, i64[1]:ro, i64",
    cache=True, parallel=True, nogil=True,
)
def _laplace_dp_from_counts(counts, site_indices, kish, positions, half_bp):
    """Exact O(N * m) Kish-scaled Laplace kernel depth sums W_O[N, m] from int32 counts[N, L_ev, 2] (D08-22)."""
    n_samples = counts.shape[0]
    m = site_indices.shape[0]
    W_O = np.empty((n_samples, m), dtype=np.float64)
    if m == 0 or n_samples == 0:
        return W_O
    if half_bp <= 0:
        for n in prange(n_samples):
            for s in range(m):
                c = site_indices[s]
                W_O[n, s] = float(np.int64(counts[n, c, 0]) + np.int64(counts[n, c, 1]))
        return W_O
    inv_scale = 1.0 / (_LAPLACE_SCALE_RATIO * float(half_bp))
    d1 = np.empty(m, dtype=np.float64)
    d1[0] = 0.0
    for s in range(1, m):
        dx = float(positions[s] - positions[s - 1])
        d1[s] = math.exp(-dx * inv_scale) if dx > 0.0 else 1.0
    for n in prange(n_samples):
        fwd = np.empty(m, dtype=np.float64)
        acc = 0.0
        for s in range(m):
            c = site_indices[s]
            v = float(np.int64(counts[n, c, 0]) + np.int64(counts[n, c, 1]))
            acc = acc * d1[s] + v
            fwd[s] = acc
        bwd = 0.0
        for idx in range(m):
            s = m - 1 - idx
            c = site_indices[s]
            v = float(np.int64(counts[n, c, 0]) + np.int64(counts[n, c, 1]))
            if s < m - 1:
                bwd = bwd * d1[s + 1] + v
            else:
                bwd = v
            W_O[n, s] = ((fwd[s] + bwd) - v) * kish[s]
    return W_O


@kernel(
    overloads="i64[2]:ro, i64[1]:ro, i64, f64, f64[1]",
    cache=True, parallel=True, nogil=True,
)
def _laplace_chunk_bwd_exit(dp_chunk, pos_chunk, half_bp, gap_decay, bwd_state):
    """Advance incoming right-boundary Laplace state backwards across ``dp_chunk[N, cm]`` and ``gap_decay``."""
    n_samples, cm = dp_chunk.shape
    if cm == 0 or n_samples == 0:
        return
    inv_scale = 1.0 / (_LAPLACE_SCALE_RATIO * float(half_bp))
    d1 = np.empty(cm, dtype=np.float64)
    d1[0] = 0.0
    for s in range(1, cm):
        dx = float(pos_chunk[s] - pos_chunk[s - 1])
        d1[s] = math.exp(-dx * inv_scale) if dx > 0.0 else 1.0
    for n in prange(n_samples):
        acc = bwd_state[n] + float(dp_chunk[n, cm - 1])
        for idx in range(1, cm):
            s = cm - 1 - idx
            acc = acc * d1[s + 1] + float(dp_chunk[n, s])
        bwd_state[n] = acc * gap_decay


@kernel(
    overloads="i64[2]:ro, f64[1]:ro, i64[1]:ro, i64, f64[1], f64[1]",
    cache=True, parallel=True, nogil=True,
)
def _laplace_chunk_with_boundaries(dp_chunk, kish_chunk, pos_chunk, half_bp, fwd_in, bwd_in):
    """Exact chunked Laplace pass over int64 dp_chunk[N, cm] with incoming boundary states fwd_in[N] (at pos_chunk[0])
    and bwd_in[N] (at pos_chunk[-1]), writing W_O[N, cm] and updating fwd_in in place to the chunk's exit state."""
    n_samples, cm = dp_chunk.shape
    W_O = np.empty((n_samples, cm), dtype=np.float64)
    if cm == 0 or n_samples == 0:
        return W_O
    inv_scale = 1.0 / (_LAPLACE_SCALE_RATIO * float(half_bp))
    d1 = np.empty(cm, dtype=np.float64)
    d1[0] = 0.0
    for s in range(1, cm):
        dx = float(pos_chunk[s] - pos_chunk[s - 1])
        d1[s] = math.exp(-dx * inv_scale) if dx > 0.0 else 1.0
    for n in prange(n_samples):
        fwd = np.empty(cm, dtype=np.float64)
        acc = fwd_in[n] + float(dp_chunk[n, 0])
        fwd[0] = acc
        for s in range(1, cm):
            acc = acc * d1[s] + float(dp_chunk[n, s])
            fwd[s] = acc
        fwd_in[n] = acc
        bwd = bwd_in[n] + float(dp_chunk[n, cm - 1])
        W_O[n, cm - 1] = ((fwd[cm - 1] + bwd) - float(dp_chunk[n, cm - 1])) * kish_chunk[cm - 1]
        for idx in range(1, cm):
            s = cm - 1 - idx
            v = float(dp_chunk[n, s])
            bwd = bwd * d1[s + 1] + v
            W_O[n, s] = ((fwd[s] + bwd) - v) * kish_chunk[s]
    return W_O


@kernel(overloads="i64, i64, i64[1], i64[1], b[1], b[1]", cache=True, inline="always", nogil=True)
def _bin_dsu_rank(K, n_valid, valid_a, valid_c, active_flag, iso_out):
    """Iterative Parity Union-Find over active-founder carrier edges (C11).

    Returns rank = k_act - n_bip and fills iso_out[f] = True for founders in unanchored bipartite components
    of size >= 2. Because each sample adds 0.5 * e symmetrically to both endpoints' haploid exposures H, any
    inactive founder (H[g] <= 1e-9) can only participate in edges with total exposure <= 2e-9 reads; excluding
    edges touching an inactive founder prevents ultra-low-exposure noise samples from spuriously anchoring or
    bridging active unidentifiable bipartite pairs (C11).
    """
    k_act = np.int64(0)
    for f in range(K):
        iso_out[f] = False
        if active_flag[f]:
            k_act += 1
    if k_act < 2:
        return np.int64(0)
    parent = np.empty(K, dtype=np.int64)
    parity = np.zeros(K, dtype=np.int8)
    odd = np.zeros(K, dtype=np.bool_)
    comp_size = np.ones(K, dtype=np.int64)
    for f in range(K):
        parent[f] = f
    for i in range(n_valid):
        a = valid_a[i]
        c = valid_c[i]
        if not (active_flag[a] and active_flag[c]):
            continue
        if a == c:
            ra = a
            while parent[ra] != ra:
                ra = parent[ra]
            odd[ra] = True
        else:
            ra = a
            pa = 0
            while parent[ra] != ra:
                pa = pa ^ int(parity[ra])
                ra = parent[ra]
            cur = a
            cp = pa
            while parent[cur] != ra:
                nxt = parent[cur]
                edge_p = int(parity[cur])
                parent[cur] = ra
                parity[cur] = cp
                cp = cp ^ edge_p
                cur = nxt
            rc = c
            pc = 0
            while parent[rc] != rc:
                pc = pc ^ int(parity[rc])
                rc = parent[rc]
            cur = c
            cp = pc
            while parent[cur] != rc:
                nxt = parent[cur]
                edge_p = int(parity[cur])
                parent[cur] = rc
                parity[cur] = cp
                cp = cp ^ edge_p
                cur = nxt
            if ra == rc:
                if pa == pc:
                    odd[ra] = True
            else:
                if comp_size[ra] < comp_size[rc]:
                    tmp_r = ra
                    ra = rc
                    rc = tmp_r
                    tmp_p = pa
                    pa = pc
                    pc = tmp_p
                parent[rc] = ra
                parity[rc] = pa ^ pc ^ 1
                if odd[rc]:
                    odd[ra] = True
                comp_size[ra] += comp_size[rc]
    n_bip = np.int64(0)
    for f in range(K):
        if active_flag[f] and parent[f] == f and not odd[f]:
            n_bip += 1
    for f in range(K):
        if active_flag[f]:
            rf = f
            while parent[rf] != rf:
                rf = parent[rf]
            if (not odd[rf]) and comp_size[rf] >= 2:
                iso_out[f] = True
    return k_act - n_bip


@kernel(
    overloads="i64*3, f64[1]:ro, i64[2]:ro*2, b[1]:ro, f64[1], b[1]*2, i64[1]*7",
    cache=True, inline="always", nogil=True,
)
def _build_bin_tables(
    b, n_samples, K, mu, x0, x1, excluded,
    raw_H, active_flag, iso_bin, valid_n, valid_a, valid_c, valid_slot, het_map, het_a, het_c,
):
    """Build per-bin carrier tables, unordered het pair map, and Parity-DSU rank once per distinct bin (A24-18)."""
    for f in range(K):
        raw_H[f] = 0.0
        active_flag[f] = False
        iso_bin[f] = False
    for idx in range(K * K):
        het_map[idx] = -1
    n_valid = np.int64(0)
    n_het = np.int64(0)
    tot_mu = 0.0
    min_mu = math.inf
    for n in range(n_samples):
        if excluded[n]:
            continue
        a = x0[n, b]
        c = x1[n, b]
        if a < 0 or a >= K or c < 0 or c >= K:
            continue
        mn = mu[n]
        if mn <= 0.0:
            continue
        tot_mu += mn
        if mn < min_mu:
            min_mu = mn
        raw_H[a] += 0.5 * mn
        raw_H[c] += 0.5 * mn
        valid_n[n_valid] = n
        valid_a[n_valid] = a
        valid_c[n_valid] = c
        if a == c:
            valid_slot[n_valid] = -1
        else:
            lo_r = a if a < c else c
            hi_r = c if a < c else a
            key = lo_r * K + hi_r
            pid = het_map[key]
            if pid < 0:
                pid = n_het
                het_map[key] = pid
                het_a[pid] = lo_r
                het_c[pid] = hi_r
                n_het += 1
            valid_slot[n_valid] = pid
        n_valid += 1
    min_raw_H = math.inf
    for f in range(K):
        if raw_H[f] > 0.0:
            active_flag[f] = True
            if raw_H[f] < min_raw_H:
                min_raw_H = raw_H[f]
    if n_valid == 0:
        return np.int64(0), np.int64(0), 0.0, 0.0, 0.0, np.int64(0)
    if math.isinf(min_raw_H):
        min_raw_H = 0.0
    rank = _bin_dsu_rank(K, n_valid, valid_a, valid_c, active_flag, iso_bin)
    return n_valid, n_het, tot_mu, min_mu, min_raw_H, rank


@kernel(
    overloads="i64*3, f64*2, f64[1]*2, i64[1]*2, f64[1]*3",
    cache=True, inline="always", nogil=True,
)
def _run_poisson_em_pairs(K, n_het, em_iters, r_null, prior_alpha, H, diag_O, het_a, het_c, het_O, r_out, M):
    """Run ``em_iters`` iterations of simultaneous K-founder Poisson EM (unpenalized when prior_alpha == 0) (A24-18)."""
    a_o = prior_alpha * r_null
    for f in range(K):
        r_out[f] = r_null
    for _ in range(em_iters):
        for f in range(K):
            M[f] = diag_O[f]
        for pid in range(n_het):
            o = het_O[pid]
            if o <= 0.0:
                continue
            a = het_a[pid]
            c = het_c[pid]
            ra = r_out[a]
            rc = r_out[c]
            den = ra + rc
            if den > 1e-30:
                M[a] += o * (ra / den)
                M[c] += o * (rc / den)
        if prior_alpha > 0.0:
            for f in range(K):
                if H[f] > 1e-9:
                    r_out[f] = (a_o + M[f]) / (prior_alpha + H[f])
                else:
                    r_out[f] = r_null
        else:
            for f in range(K):
                if H[f] > 1e-9:
                    r_out[f] = M[f] / H[f]
                else:
                    r_out[f] = r_null


@kernel(
    overloads="i64, f64, f64[2]:ro, f64[1]:ro, i64, i64[1]*3, f64[1], f64, i64",
    cache=True, inline="always", nogil=True,
)
def _yield_deviance_fstat(s, wc, W_O, mu, n_valid, valid_n, valid_a, valid_c, r, r_null, rank):
    """Compute Quasi-Poisson deviance, residual Pearson dispersion phi, df1, df2, and F-statistic (A24-18, D08-21)."""
    dev = 0.0
    chi2 = 0.0
    for i in range(n_valid):
        n = valid_n[i]
        e = mu[n] * wc
        o = W_O[n, s]
        lam0 = e * r_null
        lam1 = 0.5 * e * (r[valid_a[i]] + r[valid_c[i]])
        if o > 0.0:
            dev += 2.0 * (o * math.log((lam1 + 1e-30) / (lam0 + 1e-30)) - (lam1 - lam0))
        else:
            dev += 2.0 * (lam0 - lam1)
        lam_eff = lam1 if lam1 > 1e-6 else 1e-6
        diff = o - lam1
        chi2 += (diff * diff) / lam_eff
    if dev < 0.0:
        dev = 0.0
    df1 = np.int32(rank - 1)
    df2 = np.int32(n_valid - rank)
    phi = chi2 / float(df2) if df2 > 0 else 1.0
    if phi < 1.0:
        phi = 1.0
    return (dev / float(df1)) / phi, df1, df2, phi


@kernel(
    overloads="i64, f64, f64[2]:ro, f64[1]:ro, i64*2, i64, i64[1]*4, i64, i64[1]*2, f64[1], f64, i64, f64[1]*5",
    cache=True, inline="always", nogil=True,
)
def _score_site_fstat_fast(
    s, wc, W_O, mu, K, em_iters,
    n_valid, valid_n, valid_a, valid_c, valid_slot,
    n_het, het_a, het_c,
    raw_H, tot_mu, rank,
    H, diag_O, het_O, r, M,
):
    """Per-site unpenalized EM + F-test only (no regularized rr pass, A24-14)."""
    for f in range(K):
        H[f] = raw_H[f] * wc
    if rank < 2 or n_valid <= rank:
        return 0.0, np.int32(0), np.int32(0), 1.0, 0.0
    for f in range(K):
        diag_O[f] = 0.0
    for pid in range(n_het):
        het_O[pid] = 0.0
    tot_O = 0.0
    for i in range(n_valid):
        o = W_O[valid_n[i], s]
        tot_O += o
        if o > 0.0:
            slot = valid_slot[i]
            if slot < 0:
                diag_O[valid_a[i]] += o
            else:
                het_O[slot] += o
    tot_E = tot_mu * wc
    if tot_O <= 0.0 or tot_E <= 0.0:
        return 0.0, np.int32(0), np.int32(0), 1.0, 0.0
    r_null = tot_O / tot_E
    _run_poisson_em_pairs(K, n_het, em_iters, r_null, 0.0, H, diag_O, het_a, het_c, het_O, r, M)
    f_val, df1, df2, phi = _yield_deviance_fstat(s, wc, W_O, mu, n_valid, valid_n, valid_a, valid_c, r, r_null, rank)
    return f_val, df1, df2, phi, r_null


@kernel(
    overloads="i64, i64, f64, f64[2]:ro, f64[1]:ro, i64[2]:ro*2, b[1]:ro, i64*2, f64, b, f64[1]*2, b[1]",
    cache=True, inline="always", nogil=True,
)
def _score_site_slow_core(
    s, b, wc, W_O, mu, x0, x1, excluded, K, em_iters, prior_alpha, compute_reg,
    rho_out, exp_out, iso_out,
):
    """Exact per-site DSU + pair-aggregated EM fallback for ultra-low exposure sites (A24-18)."""
    n_samples = W_O.shape[0]
    H = np.zeros(K, dtype=np.float64)
    tot_O = 0.0
    tot_E = 0.0
    valid_n = np.empty(n_samples, dtype=np.int64)
    valid_a = np.empty(n_samples, dtype=np.int64)
    valid_c = np.empty(n_samples, dtype=np.int64)
    diag_O = np.zeros(K, dtype=np.float64)
    max_het = max(np.int64(1), min(np.int64(n_samples), K * (K - 1) // 2))
    het_map = np.full(K * K, -1, dtype=np.int64)
    het_a = np.empty(max_het, dtype=np.int64)
    het_c = np.empty(max_het, dtype=np.int64)
    het_O = np.zeros(max_het, dtype=np.float64)
    n_valid = np.int64(0)
    n_het = np.int64(0)
    for n in range(n_samples):
        if excluded[n]:
            continue
        a = x0[n, b]
        c = x1[n, b]
        if a < 0 or a >= K or c < 0 or c >= K:
            continue
        e = mu[n] * wc
        if e <= 1e-12:
            continue
        o = W_O[n, s]
        tot_O += o
        tot_E += e
        H[a] += 0.5 * e
        H[c] += 0.5 * e
        valid_n[n_valid] = n
        valid_a[n_valid] = a
        valid_c[n_valid] = c
        if o > 0.0:
            if a == c:
                diag_O[a] += o
            else:
                lo_r = a if a < c else c
                hi_r = c if a < c else a
                key = lo_r * K + hi_r
                pid = het_map[key]
                if pid < 0:
                    pid = n_het
                    het_map[key] = pid
                    het_a[pid] = lo_r
                    het_c[pid] = hi_r
                    n_het += 1
                het_O[pid] += o
        n_valid += 1

    active_flag = np.zeros(K, dtype=np.bool_)
    k_act = np.int64(0)
    for f in range(K):
        exp_out[f] = H[f]
        iso_out[f] = False
        rho_out[f] = 1.0
        if H[f] > 1e-9:
            active_flag[f] = True
            k_act += 1
    if k_act < 2:
        return 0.0, np.int32(0), np.int32(0), 1.0
    rank = _bin_dsu_rank(K, n_valid, valid_a, valid_c, active_flag, iso_out)
    if rank < 2 or n_valid <= rank or tot_O <= 0.0 or tot_E <= 0.0:
        return 0.0, np.int32(0), np.int32(0), 1.0
    r_null = tot_O / tot_E
    r = np.empty(K, dtype=np.float64)
    M = np.empty(K, dtype=np.float64)
    _run_poisson_em_pairs(K, n_het, em_iters, r_null, 0.0, H, diag_O, het_a, het_c, het_O, r, M)
    if compute_reg:
        rr = np.empty(K, dtype=np.float64)
        _run_poisson_em_pairs(K, n_het, em_iters, r_null, prior_alpha, H, diag_O, het_a, het_c, het_O, rr, M)
        inv_rn = 1.0 / (r_null if r_null > 1e-12 else 1e-12)
        for f in range(K):
            rho_out[f] = rr[f] * inv_rn
    return _yield_deviance_fstat(s, wc, W_O, mu, n_valid, valid_n, valid_a, valid_c, r, r_null, rank)


@kernel(
    overloads=(
        "i64, i64, f64, f64[2]:ro, f64[1]:ro, i64[2]:ro, i64[2]:ro, b[1]:ro, i64, i64, f64, f64[2], f64[1], "
        "i32[1], i32[1], f64[1], f64[2], b[2]"
    ),
    cache=True, nogil=True,
)
def _score_yield_site_slow(
    s, b, wc, W_O, mu, x0, x1, excluded, K, em_iters, prior_alpha,
    rho_reg, f_stat, df1_out, df2_out, phi_out, exp_hap, iso_bip_pair,
):
    """Exact per-site DSU + EM fallback writing into full [K, m] output buffers (compatibility wrapper)."""
    rho_loc = np.empty(K, dtype=np.float64)
    exp_loc = np.empty(K, dtype=np.float64)
    iso_loc = np.empty(K, dtype=np.bool_)
    f_val, df1, df2, phi = _score_site_slow_core(
        s, b, wc, W_O, mu, x0, x1, excluded, K, em_iters, prior_alpha, True,
        rho_loc, exp_loc, iso_loc,
    )
    for f in range(K):
        exp_hap[f, s] = exp_loc[f]
        iso_bip_pair[f, s] = iso_loc[f]
        rho_reg[f, s] = rho_loc[f]
    if df1 > 0:
        phi_out[s] = phi
        df1_out[s] = df1
        df2_out[s] = df2
        f_stat[s] = f_val


@kernel(
    overloads=(
        "i64, f64[2]:ro, f64[1]:ro*2, i64[2]:ro*2, b[1]:ro, i64*2, f64, b, i64,"
        " i64[1]*3, f64[2], f64[1], i32[1]*2, f64[1], f64[2], b[2]"
    ),
    cache=True, nogil=True,
)
def _founder_yield_bin_iter(
    ub, W_O, mu, W_C, x0, x1, excluded, K, em_iters, prior_alpha, compute_reg, max_het,
    used_bins, ub_off, ub_sites, rho_reg, f_stat, df1_out, df2_out, phi_out, exp_hap, iso_bip_pair,
):
    n_samples = W_O.shape[0]
    b = used_bins[ub]
    raw_H = np.empty(K, dtype=np.float64)
    active_flag = np.empty(K, dtype=np.bool_)
    iso_bin = np.empty(K, dtype=np.bool_)
    valid_n = np.empty(n_samples, dtype=np.int64)
    valid_a = np.empty(n_samples, dtype=np.int64)
    valid_c = np.empty(n_samples, dtype=np.int64)
    valid_slot = np.empty(n_samples, dtype=np.int64)
    het_map = np.empty(K * K, dtype=np.int64)
    het_a = np.empty(max_het, dtype=np.int64)
    het_c = np.empty(max_het, dtype=np.int64)
    n_valid, n_het, tot_mu, min_mu, min_raw_H, rank = _build_bin_tables(
        b, n_samples, K, mu, x0, x1, excluded,
        raw_H, active_flag, iso_bin, valid_n, valid_a, valid_c, valid_slot, het_map, het_a, het_c,
    )
    H = np.empty(K, dtype=np.float64)
    diag_O = np.empty(K, dtype=np.float64)
    het_O = np.empty(max_het, dtype=np.float64)
    r = np.empty(K, dtype=np.float64)
    rr = np.empty(K, dtype=np.float64)
    M = np.empty(K, dtype=np.float64)
    exp_loc = np.empty(K, dtype=np.float64)
    iso_loc = np.empty(K, dtype=np.bool_)
    for idx in range(ub_off[ub], ub_off[ub + 1]):
        s = ub_sites[idx]
        wc = W_C[s]
        if n_valid > 0 and min_mu * wc > 2e-12 and min_raw_H * wc > 2e-9:
            f_val, df1, df2, phi, r_null = _score_site_fstat_fast(
                s, wc, W_O, mu, K, em_iters,
                n_valid, valid_n, valid_a, valid_c, valid_slot,
                n_het, het_a, het_c, raw_H, tot_mu, rank,
                H, diag_O, het_O, r, M,
            )
            if compute_reg:
                for f in range(K):
                    exp_hap[f, s] = H[f]
                    iso_bip_pair[f, s] = iso_bin[f]
                if df1 > 0:
                    _run_poisson_em_pairs(
                        K, n_het, em_iters, r_null, prior_alpha, H, diag_O, het_a, het_c, het_O, rr, M
                    )
                    inv_rn = 1.0 / (r_null if r_null > 1e-12 else 1e-12)
                    for f in range(K):
                        rho_reg[f, s] = rr[f] * inv_rn
            if df1 > 0:
                phi_out[s] = phi
                df1_out[s] = df1
                df2_out[s] = df2
                f_stat[s] = f_val
        else:
            f_val, df1, df2, phi = _score_site_slow_core(
                s, b, wc, W_O, mu, x0, x1, excluded, K, em_iters, prior_alpha, compute_reg,
                rr, exp_loc, iso_loc,
            )
            if compute_reg:
                for f in range(K):
                    exp_hap[f, s] = exp_loc[f]
                    iso_bip_pair[f, s] = iso_loc[f]
                    rho_reg[f, s] = rr[f]
            if df1 > 0:
                phi_out[s] = phi
                df1_out[s] = df1
                df2_out[s] = df2
                f_stat[s] = f_val

@kernel(
    overloads=(
        "i64, f64[1]:ro, i64[2]:ro*2, b[1]:ro, i64, i64,"
        " i64[1], f64[2], b[2], i64[2]*6, i64[1]*2, f64[1]*3, i64[1]"
    ),
    cache=True, nogil=True,
)
def _founder_yield_build_bin_iter(
    ub, mu, x0, x1, excluded, n_samples, K,
    used_bins, bin_raw_H, bin_iso, bin_valid_n, bin_valid_a, bin_valid_c, bin_valid_slot,
    bin_het_a, bin_het_c, bin_n_valid, bin_n_het, bin_tot_mu, bin_min_mu, bin_min_raw_H, bin_rank,
):
    active_flag = np.empty(K, dtype=np.bool_)
    het_map = np.empty(K * K, dtype=np.int64)
    nv, nh, tmu, mmu, mrh, rnk = _build_bin_tables(
        used_bins[ub], n_samples, K, mu, x0, x1, excluded,
        bin_raw_H[ub], active_flag, bin_iso[ub],
        bin_valid_n[ub], bin_valid_a[ub], bin_valid_c[ub], bin_valid_slot[ub],
        het_map, bin_het_a[ub], bin_het_c[ub],
    )
    bin_n_valid[ub] = nv
    bin_n_het[ub] = nh
    bin_tot_mu[ub] = tmu
    bin_min_mu[ub] = mmu
    bin_min_raw_H[ub] = mrh
    bin_rank[ub] = rnk

@kernel(
    overloads=(
        "i64, f64[2]:ro, f64[1]:ro*2, i64[2]:ro*2, i64[1]:ro, b[1]:ro, i64*2, f64, b, i64*3,"
        " i64[1], f64[2], b[2], i64[2]*6, i64[1]*2, f64[1]*3, i64[1],"
        " f64[2], f64[1], i32[1]*2, f64[1], f64[2], b[2]"
    ),
    cache=True, nogil=True,
)
def _founder_yield_site_iter(
    s, W_O, mu, W_C, x0, x1, site_bin, excluded, K, em_iters, prior_alpha, compute_reg, max_het, b_min, b_max,
    bin_to_ub, bin_raw_H, bin_iso, bin_valid_n, bin_valid_a, bin_valid_c, bin_valid_slot,
    bin_het_a, bin_het_c, bin_n_valid, bin_n_het, bin_tot_mu, bin_min_mu, bin_min_raw_H, bin_rank,
    rho_reg, f_stat, df1_out, df2_out, phi_out, exp_hap, iso_bip_pair,
):
    b = site_bin[s]
    wc = W_C[s]
    if b < b_min or b > b_max or wc <= 0.0:
        return
    ub = bin_to_ub[b - b_min]
    if ub < 0:
        return
    n_valid = bin_n_valid[ub]
    if n_valid > 0 and bin_min_mu[ub] * wc > 2e-12 and bin_min_raw_H[ub] * wc > 2e-9:
        H = np.empty(K, dtype=np.float64)
        diag_O = np.empty(K, dtype=np.float64)
        het_O = np.empty(max_het, dtype=np.float64)
        r = np.empty(K, dtype=np.float64)
        M = np.empty(K, dtype=np.float64)
        f_val, df1, df2, phi, r_null = _score_site_fstat_fast(
            np.int64(s), wc, W_O, mu, K, em_iters,
            n_valid, bin_valid_n[ub], bin_valid_a[ub], bin_valid_c[ub], bin_valid_slot[ub],
            bin_n_het[ub], bin_het_a[ub], bin_het_c[ub],
            bin_raw_H[ub], bin_tot_mu[ub], bin_rank[ub],
            H, diag_O, het_O, r, M,
        )
        if compute_reg:
            for f in range(K):
                exp_hap[f, s] = H[f]
                iso_bip_pair[f, s] = bin_iso[ub, f]
            if df1 > 0:
                rr = np.empty(K, dtype=np.float64)
                _run_poisson_em_pairs(
                    K, bin_n_het[ub], em_iters, r_null, prior_alpha,
                    H, diag_O, bin_het_a[ub], bin_het_c[ub], het_O, rr, M,
                )
                inv_rn = 1.0 / (r_null if r_null > 1e-12 else 1e-12)
                for f in range(K):
                    rho_reg[f, s] = rr[f] * inv_rn
        if df1 > 0:
            phi_out[s] = phi
            df1_out[s] = df1
            df2_out[s] = df2
            f_stat[s] = f_val
    else:
        rr = np.empty(K, dtype=np.float64)
        exp_loc = np.empty(K, dtype=np.float64)
        iso_loc = np.empty(K, dtype=np.bool_)
        f_val, df1, df2, phi = _score_site_slow_core(
            np.int64(s), b, wc, W_O, mu, x0, x1, excluded, K, em_iters, prior_alpha, compute_reg,
            rr, exp_loc, iso_loc,
        )
        if compute_reg:
            for f in range(K):
                exp_hap[f, s] = exp_loc[f]
                iso_bip_pair[f, s] = iso_loc[f]
                rho_reg[f, s] = rr[f]
        if df1 > 0:
            phi_out[s] = phi
            df1_out[s] = df1
            df2_out[s] = df2
            f_stat[s] = f_val

@kernel(
    overloads="f64[2]:ro, f64[1]:ro, f64[1]:ro, i64[2]:ro, i64[2]:ro, i64[1]:ro, b[1]:ro, i64, i64, f64, b",
    cache=True, parallel=True, nogil=True,
)
def _founder_yield_core(W_O, mu, W_C, x0, x1, site_bin, excluded, K, em_iters, prior_alpha, compute_reg):
    """Unified full-K Quasi-Poisson EM kernel (A24-14 + A24-18).

    When ``compute_reg=False``, skips regularized ``rr`` EM and allocates zero ``[K, m]`` buffers (returning
    empty ``(K, 0)`` placeholders), computing only ``(f_stat, df1, df2, phi)`` for the F-test screen.
    """
    n_samples, m = W_O.shape
    n_bins = x0.shape[1]
    reg_cols = m if compute_reg else np.int64(0)
    rho_reg = np.ones((K, reg_cols), dtype=np.float64)
    f_stat = np.zeros(m, dtype=np.float64)
    df1_out = np.zeros(m, dtype=np.int32)
    df2_out = np.zeros(m, dtype=np.int32)
    phi_out = np.ones(m, dtype=np.float64)
    exp_hap = np.zeros((K, reg_cols), dtype=np.float64)
    iso_bip_pair = np.zeros((K, reg_cols), dtype=np.bool_)
    if m == 0 or K < 2 or n_samples == 0 or n_bins == 0:
        return rho_reg, f_stat, df1_out, df2_out, phi_out, exp_hap, iso_bip_pair

    b_min = n_bins
    b_max = np.int64(-1)
    for s in range(m):
        b = site_bin[s]
        if 0 <= b < n_bins and W_C[s] > 0.0:
            if b < b_min:
                b_min = b
            if b > b_max:
                b_max = b
    if b_max < b_min:
        return rho_reg, f_stat, df1_out, df2_out, phi_out, exp_hap, iso_bip_pair
    span_bins = b_max - b_min + 1
    bin_counts = np.zeros(span_bins, dtype=np.int64)
    for s in range(m):
        b = site_bin[s]
        if 0 <= b < n_bins and W_C[s] > 0.0:
            bin_counts[b - b_min] += 1
    n_used = np.int64(0)
    bin_to_ub = np.full(span_bins, -1, dtype=np.int64)
    for bi in range(span_bins):
        if bin_counts[bi] > 0:
            bin_to_ub[bi] = n_used
            n_used += 1
    if n_used == 0:
        return rho_reg, f_stat, df1_out, df2_out, phi_out, exp_hap, iso_bip_pair

    used_bins = np.empty(n_used, dtype=np.int64)
    ub_off = np.empty(n_used + 1, dtype=np.int64)
    ub_off[0] = 0
    for bi in range(span_bins):
        ub = bin_to_ub[bi]
        if ub >= 0:
            used_bins[ub] = b_min + bi
            ub_off[ub + 1] = ub_off[ub] + bin_counts[bi]
    cursor = np.empty(n_used, dtype=np.int64)
    for ub in range(n_used):
        cursor[ub] = ub_off[ub]
    ub_sites = np.empty(ub_off[n_used], dtype=np.int64)
    for s in range(m):
        b = site_bin[s]
        if 0 <= b < n_bins and W_C[s] > 0.0:
            ub = bin_to_ub[b - b_min]
            pos = cursor[ub]
            ub_sites[pos] = s
            cursor[ub] = pos + 1

    max_het = max(np.int64(1), min(np.int64(n_samples), K * (K - 1) // 2))

    if n_used >= 64:
        for ub in prange(n_used):
            _founder_yield_bin_iter(
                np.int64(ub), W_O, mu, W_C, x0, x1, excluded, K, em_iters, prior_alpha, compute_reg, max_het,
                used_bins, ub_off, ub_sites, rho_reg, f_stat, df1_out, df2_out, phi_out, exp_hap, iso_bip_pair,
            )
    else:
        bin_raw_H = np.empty((n_used, K), dtype=np.float64)
        bin_iso = np.empty((n_used, K), dtype=np.bool_)
        bin_valid_n = np.empty((n_used, n_samples), dtype=np.int64)
        bin_valid_a = np.empty((n_used, n_samples), dtype=np.int64)
        bin_valid_c = np.empty((n_used, n_samples), dtype=np.int64)
        bin_valid_slot = np.empty((n_used, n_samples), dtype=np.int64)
        bin_het_a = np.empty((n_used, max_het), dtype=np.int64)
        bin_het_c = np.empty((n_used, max_het), dtype=np.int64)
        bin_n_valid = np.zeros(n_used, dtype=np.int64)
        bin_n_het = np.zeros(n_used, dtype=np.int64)
        bin_tot_mu = np.zeros(n_used, dtype=np.float64)
        bin_min_mu = np.zeros(n_used, dtype=np.float64)
        bin_min_raw_H = np.zeros(n_used, dtype=np.float64)
        bin_rank = np.zeros(n_used, dtype=np.int64)
        for ub in prange(n_used):
            _founder_yield_build_bin_iter(
                np.int64(ub), mu, x0, x1, excluded, np.int64(n_samples), K,
                used_bins, bin_raw_H, bin_iso, bin_valid_n, bin_valid_a, bin_valid_c, bin_valid_slot,
                bin_het_a, bin_het_c, bin_n_valid, bin_n_het, bin_tot_mu, bin_min_mu, bin_min_raw_H, bin_rank,
            )
        for s in prange(m):
            _founder_yield_site_iter(
                np.int64(s), W_O, mu, W_C, x0, x1, site_bin, excluded, K, em_iters, prior_alpha, compute_reg,
                max_het, b_min, b_max,
                bin_to_ub, bin_raw_H, bin_iso, bin_valid_n, bin_valid_a, bin_valid_c, bin_valid_slot,
                bin_het_a, bin_het_c, bin_n_valid, bin_n_het, bin_tot_mu, bin_min_mu, bin_min_raw_H, bin_rank,
                rho_reg, f_stat, df1_out, df2_out, phi_out, exp_hap, iso_bip_pair,
            )

    return rho_reg, f_stat, df1_out, df2_out, phi_out, exp_hap, iso_bip_pair


@kernel(
    overloads=(
        "i64, f64[2]:ro, f64[1]:ro*2, i64[2]:ro*2, i64[1]:ro, b[1]:ro, i64[1]:ro, i64*2, f64, i64,"
        " f64[2]*2, b[2]"
    ),
    cache=True, nogil=True,
)
def _founder_yield_reg_site(
    j, W_O, mu, W_C, x0, x1, site_bin, excluded, cols, K, em_iters, prior_alpha, max_het,
    rho_reg, exp_hap, iso_bip,
):
    n_samples = W_O.shape[0]
    n_bins = x0.shape[1]
    s = cols[j]
    b = site_bin[s]
    wc = W_C[s]
    if b < 0 or b >= n_bins or wc <= 0.0:
        return
    H = np.zeros(K, dtype=np.float64)
    tot_O = 0.0
    tot_E = 0.0
    valid_a = np.empty(n_samples, dtype=np.int64)
    valid_c = np.empty(n_samples, dtype=np.int64)
    diag_O = np.zeros(K, dtype=np.float64)
    het_map = np.full(K * K, -1, dtype=np.int64)
    het_a = np.empty(max_het, dtype=np.int64)
    het_c = np.empty(max_het, dtype=np.int64)
    het_O = np.zeros(max_het, dtype=np.float64)
    n_valid = np.int64(0)
    n_het = np.int64(0)
    for n in range(n_samples):
        if excluded[n]:
            continue
        a = x0[n, b]
        c = x1[n, b]
        if a < 0 or a >= K or c < 0 or c >= K:
            continue
        e = mu[n] * wc
        if e <= 1e-12:
            continue
        o = W_O[n, s]
        tot_O += o
        tot_E += e
        H[a] += 0.5 * e
        H[c] += 0.5 * e
        valid_a[n_valid] = a
        valid_c[n_valid] = c
        if o > 0.0:
            if a == c:
                diag_O[a] += o
            else:
                lo_r = a if a < c else c
                hi_r = c if a < c else a
                key = lo_r * K + hi_r
                pid = het_map[key]
                if pid < 0:
                    pid = n_het
                    het_map[key] = pid
                    het_a[pid] = lo_r
                    het_c[pid] = hi_r
                    n_het += 1
                het_O[pid] += o
        n_valid += 1
    active_flag = np.zeros(K, dtype=np.bool_)
    k_act = np.int64(0)
    for f in range(K):
        exp_hap[f, j] = H[f]
        if H[f] > 1e-9:
            active_flag[f] = True
            k_act += 1
    if k_act < 2:
        return
    iso_loc = np.empty(K, dtype=np.bool_)
    rank = _bin_dsu_rank(K, n_valid, valid_a, valid_c, active_flag, iso_loc)
    for f in range(K):
        iso_bip[f, j] = iso_loc[f]
    if rank < 2 or n_valid <= rank or tot_O <= 0.0 or tot_E <= 0.0:
        return
    r_null = tot_O / tot_E
    rr = np.empty(K, dtype=np.float64)
    M = np.empty(K, dtype=np.float64)
    _run_poisson_em_pairs(K, n_het, em_iters, r_null, prior_alpha, H, diag_O, het_a, het_c, het_O, rr, M)
    inv_rn = 1.0 / (r_null if r_null > 1e-12 else 1e-12)
    for f in range(K):
        rho_reg[f, j] = rr[f] * inv_rn

@kernel(
    overloads="f64[2]:ro, f64[1]:ro, f64[1]:ro, i64[2]:ro, i64[2]:ro, i64[1]:ro, b[1]:ro, i64[1]:ro, i64, i64, f64",
    cache=True, parallel=True, nogil=True,
)
def _founder_yield_reg_at_sites(W_O, mu, W_C, x0, x1, site_bin, excluded, cols, K, em_iters, prior_alpha):
    """Evaluate regularized yield EM, haploid exposure and bipartite flags ONLY on F-test-passing sites (A24-14)."""
    n_samples = W_O.shape[0]
    n_bins = x0.shape[1]
    n_sel = cols.shape[0]
    rho_reg = np.ones((K, n_sel), dtype=np.float64)
    exp_hap = np.zeros((K, n_sel), dtype=np.float64)
    iso_bip = np.zeros((K, n_sel), dtype=np.bool_)
    if n_sel == 0 or K < 2 or n_samples == 0 or n_bins == 0:
        return rho_reg, exp_hap, iso_bip
    max_het = max(np.int64(1), min(np.int64(n_samples), K * (K - 1) // 2))
    for j in prange(n_sel):
        _founder_yield_reg_site(
            np.int64(j), W_O, mu, W_C, x0, x1, site_bin, excluded, cols, K, em_iters, prior_alpha, max_het,
            rho_reg, exp_hap, iso_bip,
        )
    return rho_reg, exp_hap, iso_bip


@kernel(
    overloads=(
        "i64, f64[2]:ro, f64[1]:ro*2, i64[2]:ro*2, f64[2]:ro, i64[1]:ro, b[1]:ro, i64*2, i64,"
        " f64[1], i32[1], f64[1]*2"
    ),
    cache=True, nogil=True,
)
def _founder_yield_weighted_site(
    s, W_O, mu, W_C, x0, x1, W_bin, site_bin, excluded, K, em_iters, max_het,
    f_stat, df1_out, df2_out, phi_out,
):
    """Per-site weighted Quasi-Poisson EM F-test using continuous carrier weights W_bin[N, B] (D08-17, D08-02)."""
    n_samples = W_O.shape[0]
    n_bins = x0.shape[1]
    b = site_bin[s]
    wc = W_C[s]
    if b < 0 or b >= n_bins or wc <= 0.0:
        return
    H = np.zeros(K, dtype=np.float64)
    tot_O = 0.0
    tot_E = 0.0
    n_eff = 0.0
    valid_n = np.empty(n_samples, dtype=np.int64)
    valid_a = np.empty(n_samples, dtype=np.int64)
    valid_c = np.empty(n_samples, dtype=np.int64)
    valid_w = np.empty(n_samples, dtype=np.float64)
    diag_O = np.zeros(K, dtype=np.float64)
    het_map = np.full(K * K, -1, dtype=np.int64)
    het_a = np.empty(max_het, dtype=np.int64)
    het_c = np.empty(max_het, dtype=np.int64)
    het_O = np.zeros(max_het, dtype=np.float64)
    n_valid = np.int64(0)
    n_het = np.int64(0)
    for n in range(n_samples):
        if excluded[n]:
            continue
        w = W_bin[n, b]
        if w <= 0.0:
            continue
        a = x0[n, b]
        c = x1[n, b]
        if a < 0 or a >= K or c < 0 or c >= K:
            continue
        e_raw = mu[n] * wc
        if e_raw <= 1e-12:
            continue
        e_w = w * e_raw
        o_w = w * W_O[n, s]
        tot_O += o_w
        tot_E += e_w
        n_eff += w
        H[a] += 0.5 * e_w
        H[c] += 0.5 * e_w
        valid_n[n_valid] = n
        valid_a[n_valid] = a
        valid_c[n_valid] = c
        valid_w[n_valid] = w
        if o_w > 0.0:
            if a == c:
                diag_O[a] += o_w
            else:
                lo_r = a if a < c else c
                hi_r = c if a < c else a
                key = lo_r * K + hi_r
                pid = het_map[key]
                if pid < 0:
                    pid = n_het
                    het_map[key] = pid
                    het_a[pid] = lo_r
                    het_c[pid] = hi_r
                    n_het += 1
                het_O[pid] += o_w
        n_valid += 1
    active_flag = np.zeros(K, dtype=np.bool_)
    k_act = np.int64(0)
    for f in range(K):
        if H[f] > 1e-9:
            active_flag[f] = True
            k_act += 1
    if k_act < 2:
        return
    iso_loc = np.empty(K, dtype=np.bool_)
    rank = _bin_dsu_rank(K, n_valid, valid_a, valid_c, active_flag, iso_loc)
    df2 = n_eff - float(rank)
    if rank < 2 or df2 <= 1e-9 or tot_O <= 0.0 or tot_E <= 0.0:
        return
    r_null = tot_O / tot_E
    r = np.empty(K, dtype=np.float64)
    M = np.empty(K, dtype=np.float64)
    _run_poisson_em_pairs(K, n_het, em_iters, r_null, 0.0, H, diag_O, het_a, het_c, het_O, r, M)
    dev = 0.0
    chi2 = 0.0
    for i in range(n_valid):
        n = valid_n[i]
        w = valid_w[i]
        e_raw = mu[n] * wc
        o_raw = W_O[n, s]
        lam0 = e_raw * r_null
        lam1 = 0.5 * e_raw * (r[valid_a[i]] + r[valid_c[i]])
        if o_raw > 0.0:
            dev += w * 2.0 * (o_raw * math.log((lam1 + 1e-30) / (lam0 + 1e-30)) - (lam1 - lam0))
        else:
            dev += w * 2.0 * (lam0 - lam1)
        lam_eff = lam1 if lam1 > 1e-6 else 1e-6
        diff = o_raw - lam1
        chi2 += w * (diff * diff) / lam_eff
    if dev < 0.0:
        dev = 0.0
    phi = chi2 / df2
    if phi < 1.0:
        phi = 1.0
    df1 = np.int32(rank - 1)
    phi_out[s] = phi
    df1_out[s] = df1
    df2_out[s] = df2
    f_stat[s] = (dev / float(df1)) / phi


@kernel(
    overloads="f64[2]:ro, f64[1]:ro*2, i64[2]:ro*2, f64[2]:ro, i64[1]:ro, b[1]:ro, i64*2",
    cache=True, parallel=True, nogil=True,
)
def _founder_yield_weighted_core(W_O, mu, W_C, x0, x1, W_bin, site_bin, excluded, K, em_iters):
    """Weighted full-K Quasi-Poisson F-test kernel over continuous carrier weights W_bin[N, B] (D08-17, D08-02)."""
    n_samples, m = W_O.shape
    f_stat = np.zeros(m, dtype=np.float64)
    df1_out = np.zeros(m, dtype=np.int32)
    df2_out = np.zeros(m, dtype=np.float64)
    phi_out = np.ones(m, dtype=np.float64)
    if m == 0 or K < 2 or n_samples == 0 or x0.shape[1] == 0:
        return f_stat, df1_out, df2_out, phi_out
    max_het = max(np.int64(1), min(np.int64(n_samples), K * (K - 1) // 2))
    for s in prange(m):
        _founder_yield_weighted_site(
            np.int64(s), W_O, mu, W_C, x0, x1, W_bin, site_bin, excluded, K, em_iters, max_het,
            f_stat, df1_out, df2_out, phi_out,
        )
    return f_stat, df1_out, df2_out, phi_out


@kernel(
    overloads=(
        "i64, f64[2]:ro, f64[1]:ro*2, i64[2]:ro*2, f64[2]:ro, i64[1]:ro, b[1]:ro, i64[1]:ro, i64*2, f64, i64,"
        " f64[2]*2, b[2]"
    ),
    cache=True, nogil=True,
)
def _founder_yield_reg_weighted_site(
    j, W_O, mu, W_C, x0, x1, W_bin, site_bin, excluded, cols, K, em_iters, prior_alpha, max_het,
    rho_reg, exp_hap, iso_bip,
):
    n_samples = W_O.shape[0]
    n_bins = x0.shape[1]
    s = cols[j]
    b = site_bin[s]
    wc = W_C[s]
    if b < 0 or b >= n_bins or wc <= 0.0:
        return
    H = np.zeros(K, dtype=np.float64)
    tot_O = 0.0
    tot_E = 0.0
    n_eff = 0.0
    valid_a = np.empty(n_samples, dtype=np.int64)
    valid_c = np.empty(n_samples, dtype=np.int64)
    diag_O = np.zeros(K, dtype=np.float64)
    het_map = np.full(K * K, -1, dtype=np.int64)
    het_a = np.empty(max_het, dtype=np.int64)
    het_c = np.empty(max_het, dtype=np.int64)
    het_O = np.zeros(max_het, dtype=np.float64)
    n_valid = np.int64(0)
    n_het = np.int64(0)
    for n in range(n_samples):
        if excluded[n]:
            continue
        w = W_bin[n, b]
        if w <= 0.0:
            continue
        a = x0[n, b]
        c = x1[n, b]
        if a < 0 or a >= K or c < 0 or c >= K:
            continue
        e_raw = mu[n] * wc
        if e_raw <= 1e-12:
            continue
        e_w = w * e_raw
        o_w = w * W_O[n, s]
        tot_O += o_w
        tot_E += e_w
        n_eff += w
        H[a] += 0.5 * e_w
        H[c] += 0.5 * e_w
        valid_a[n_valid] = a
        valid_c[n_valid] = c
        if o_w > 0.0:
            if a == c:
                diag_O[a] += o_w
            else:
                lo_r = a if a < c else c
                hi_r = c if a < c else a
                key = lo_r * K + hi_r
                pid = het_map[key]
                if pid < 0:
                    pid = n_het
                    het_map[key] = pid
                    het_a[pid] = lo_r
                    het_c[pid] = hi_r
                    n_het += 1
                het_O[pid] += o_w
        n_valid += 1
    active_flag = np.zeros(K, dtype=np.bool_)
    k_act = np.int64(0)
    for f in range(K):
        exp_hap[f, j] = H[f]
        if H[f] > 1e-9:
            active_flag[f] = True
            k_act += 1
    if k_act < 2:
        return
    iso_loc = np.empty(K, dtype=np.bool_)
    rank = _bin_dsu_rank(K, n_valid, valid_a, valid_c, active_flag, iso_loc)
    for f in range(K):
        iso_bip[f, j] = iso_loc[f]
    if rank < 2 or n_eff <= float(rank) + 1e-9 or tot_O <= 0.0 or tot_E <= 0.0:
        return
    r_null = tot_O / tot_E
    rr = np.empty(K, dtype=np.float64)
    M = np.empty(K, dtype=np.float64)
    _run_poisson_em_pairs(K, n_het, em_iters, r_null, prior_alpha, H, diag_O, het_a, het_c, het_O, rr, M)
    inv_rn = 1.0 / (r_null if r_null > 1e-12 else 1e-12)
    for f in range(K):
        rho_reg[f, j] = rr[f] * inv_rn


@kernel(
    overloads="f64[2]:ro, f64[1]:ro*2, i64[2]:ro*2, f64[2]:ro, i64[1]:ro, b[1]:ro, i64[1]:ro, i64*2, f64",
    cache=True, parallel=True, nogil=True,
)
def _founder_yield_reg_weighted_at_sites(
    W_O, mu, W_C, x0, x1, W_bin, site_bin, excluded, cols, K, em_iters, prior_alpha
):
    """Regularized yield EM with continuous carrier weights W_bin[N, B] on F-test-passing sites (D08-17, D08-02)."""
    n_samples = W_O.shape[0]
    n_bins = x0.shape[1]
    n_sel = cols.shape[0]
    rho_reg = np.ones((K, n_sel), dtype=np.float64)
    exp_hap = np.zeros((K, n_sel), dtype=np.float64)
    iso_bip = np.zeros((K, n_sel), dtype=np.bool_)
    if n_sel == 0 or K < 2 or n_samples == 0 or n_bins == 0:
        return rho_reg, exp_hap, iso_bip
    max_het = max(np.int64(1), min(np.int64(n_samples), K * (K - 1) // 2))
    for j in prange(n_sel):
        _founder_yield_reg_weighted_site(
            np.int64(j), W_O, mu, W_C, x0, x1, W_bin, site_bin, excluded, cols, K, em_iters, prior_alpha, max_het,
            rho_reg, exp_hap, iso_bip,
        )
    return rho_reg, exp_hap, iso_bip


def _founder_yield_em(W_O, mu, W_C, x0, x1, site_bin, excluded, K, em_iters, prior_alpha):
    """Full [K, m] Quasi-Poisson EM wrapper (compatibility entry point for direct unit tests)."""
    return _founder_yield_core(W_O, mu, W_C, x0, x1, site_bin, excluded, K, em_iters, prior_alpha, True)


def estimate_component_yields(
    counts: np.ndarray,
    site_indices: np.ndarray,
    positions: np.ndarray,
    x0: np.ndarray,
    x1: np.ndarray,
    bin_edges: np.ndarray,
    excluded: np.ndarray,
    n_founders: int,
    mu: np.ndarray,
    site_dp: np.ndarray,
    denom: float,
    *,
    windows_bp: tuple[int, ...] = YIELD_WINDOWS_BP,
    f_alpha: float = YIELD_F_ALPHA,
    gain_f_alpha: float = YIELD_GAIN_F_ALPHA,
    em_iters: int = YIELD_EM_ITERS,
    prior_alpha: float = YIELD_PRIOR_ALPHA,
    rho_floor: float = YIELD_RHO_FLOOR,
    rho_ceiling: float = YIELD_RHO_CEILING,
    ref_quantile: float = YIELD_REF_QUANTILE,
    min_exposure: float = YIELD_MIN_EXPOSURE,
    gain_rho_min: float = COPY_GAIN_RHO_MIN,
    depth: np.ndarray | None = None,
    median_site_dp: float | None = None,
    sample_bin_weights: np.ndarray | None = None,
) -> ComponentYieldEstimate:
    """Estimate multi-scale per-founder loss-clamped read yields for one painted component (D08-22, D08-17, D08-02).

    Each scale in ``windows_bp`` uses a Kish-scaled Laplace distance kernel ``exp(-|dx|/scale)`` (exact O(N * m),
    C^0 continuous in marker bp positions, 0/1-swap and reversal invariant; single-site when scale <= 0). Exposure
    filtering uses a C^1 smoothstep weight on ``[0.5 * min_exposure, 1.5 * min_exposure]`` inside a continuous
    weighted quantile and smooth shrinkage ``r_norm -> 1.0``. Across scales, active windows are softly blended by
    their excess log10 p-value above ``f_alpha / len(windows)`` (and ``gain_f_alpha / len(windows)``) with a C^1
    activation ramp over one decade ``[0.1 * alpha, alpha]``, eliminating all boundary/scale/exposure cliffs while
    preserving clean-null FPR. Optional ``sample_bin_weights`` float64[N, B] weights each carrier continuously by
    posterior pair mass and ``1 - contamination_weight``.
    """
    site_idx = np.asarray(site_indices, dtype=np.int64)
    pos_a = np.asarray(positions, dtype=np.int64)
    m = len(site_idx)
    K = int(n_founders)
    n_samples = counts.shape[0]
    n_bins = max(0, len(bin_edges) - 1)

    empty = ComponentYieldEstimate(
        active_sites=np.zeros(0, dtype=np.int64),
        rho_loss=np.ones((K, 0), dtype=np.float64),
        pval=np.ones(m, dtype=np.float64),
        phi=np.ones(m, dtype=np.float64),
        f_stat=np.zeros(m, dtype=np.float64),
        gain_sites=np.zeros(0, dtype=np.int64),
        gain_rho=np.ones((K, 0), dtype=np.float64),
    )
    if m == 0 or K < 2 or n_samples == 0 or n_bins == 0 or denom <= 1e-9 or not windows_bp:
        return empty

    windows = tuple(int(w) for w in windows_bp)
    per_window_alpha = float(f_alpha) / float(len(windows))
    raw_gain_alpha = float(gain_f_alpha) / float(len(windows))
    per_window_test_alpha = max(per_window_alpha, raw_gain_alpha)
    log10_loss_thr = -math.log10(max(per_window_alpha, 1e-300))
    log10_gain_thr = -math.log10(max(raw_gain_alpha, 1e-300))
    site_bin = (np.searchsorted(np.asarray(bin_edges, dtype=np.int64), pos_a, side="right") - 1).astype(np.int64)

    site_dp_arr = np.asarray(site_dp, dtype=np.float64)
    if median_site_dp is None:
        positive_dp = site_dp_arr[site_dp_arr > 0]
        med_site_dp = float(np.median(positive_dp)) if len(positive_dp) else 1.0
    else:
        med_site_dp = float(median_site_dp)
    mu_ro = _frozen(mu, np.float64)
    x0_ro = _frozen(x0, np.int64)
    x1_ro = _frozen(x1, np.int64)
    excl_ro = _frozen(excluded, np.bool_)
    wbin_ro = None if sample_bin_weights is None else _frozen(np.clip(sample_bin_weights, 0.0, 1.0), np.float64)

    best_pval = np.ones(m, dtype=np.float64)
    best_phi = np.ones(m, dtype=np.float64)
    best_f = np.zeros(m, dtype=np.float64)
    # Per-site soft multi-scale accumulators: gc -> list of (score_excess, ramp_weight, rho_vec).
    loss_terms: dict[int, list[tuple[float, float, np.ndarray]]] = {}
    gain_terms: dict[int, list[tuple[float, float, np.ndarray]]] = {}

    def _apply_window(
        c0: int, c1: int, W_O_chunk: np.ndarray, W_C_chunk: np.ndarray, mean_dp_chunk: np.ndarray
    ) -> None:
        cm = c1 - c0
        wo_ro = _frozen(W_O_chunk, np.float64)
        wc_ro = _frozen(W_C_chunk, np.float64)
        sb_ro = _frozen(site_bin[c0:c1], np.int64)
        with bounded_team(cm):
            if wbin_ro is None:
                _, f_stat, df1, df2, phi, _, _ = _founder_yield_core(
                    wo_ro, mu_ro, wc_ro, x0_ro, x1_ro, sb_ro, excl_ro, K, int(em_iters), float(prior_alpha), False,
                )
            else:
                f_stat, df1, df2, phi = _founder_yield_weighted_core(
                    wo_ro, mu_ro, wc_ro, x0_ro, x1_ro, wbin_ro, sb_ro, excl_ro, K, int(em_iters),
                )
        valid = (df1 > 0) & (df2 > 0.0) & (f_stat > 0.0)
        pval = np.ones(cm, dtype=np.float64)
        if np.any(valid):
            pval[valid] = f_dist.sf(f_stat[valid], df1[valid], df2[valid])
        win_tested = pval < per_window_test_alpha

        if np.any(win_tested):
            cols = np.flatnonzero(win_tested).astype(np.int64)
            with bounded_team(len(cols)):
                if wbin_ro is None:
                    r_act, h_act, bip_act = _founder_yield_reg_at_sites(
                        wo_ro, mu_ro, wc_ro, x0_ro, x1_ro, sb_ro, excl_ro,
                        _frozen(cols, np.int64), K, int(em_iters), float(prior_alpha),
                    )
                else:
                    r_act, h_act, bip_act = _founder_yield_reg_weighted_at_sites(
                        wo_ro, mu_ro, wc_ro, x0_ro, x1_ro, wbin_ro, sb_ro, excl_ro,
                        _frozen(cols, np.int64), K, int(em_iters), float(prior_alpha),
                    )
            win_rel_dp = mean_dp_chunk[cols] / max(med_site_dp, 1e-9)
            inv_win_cap = 1.0 / np.maximum(win_rel_dp, 1e-6)
            # C^1 smooth exposure reliability weight on [0.5 * min_exposure, 1.5 * min_exposure] (D08-22).
            exp_span = max(float(min_exposure), 1e-12)
            w_exp = _smoothstep_arr((h_act - 0.5 * float(min_exposure)) / exp_span)
            w_ok = np.where(bip_act, 0.0, w_exp)
            ref_scale = np.ones(len(cols), dtype=np.float64)
            q_ref = float(ref_quantile)
            for j in range(len(cols)):
                upper = max(1e-6, _weighted_quantile(r_act[:, j], w_ok[:, j], q_ref))
                ref_scale[j] = min(upper, float(inv_win_cap[j]))
            r_raw = np.clip(r_act / ref_scale[None, :], float(rho_floor), float(rho_ceiling))
            r_norm = 1.0 + w_ok * (r_raw - 1.0)
            gcols = c0 + cols
            p_cols = pval[cols]
            for j in range(len(cols)):
                gc = int(gcols[j])
                pv = float(p_cols[j])
                neg_log10_p = -math.log10(max(pv, 1e-300))
                if pv < raw_gain_alpha:
                    s_g = max(0.0, neg_log10_p - log10_gain_thr)
                    w_g = float(_smoothstep_scalar(s_g))
                    if w_g > 0.0:
                        gain_terms.setdefault(gc, []).append((s_g, w_g, r_norm[:, j].copy()))
                if pv < per_window_alpha:
                    s_l = max(0.0, neg_log10_p - log10_loss_thr)
                    w_l = float(_smoothstep_scalar(s_l))
                    if w_l > 0.0:
                        loss_terms.setdefault(gc, []).append((s_l, w_l, np.minimum(r_norm[:, j], 1.0)))

        better = pval < best_pval[c0:c1]
        if np.any(better):
            bcols = np.flatnonzero(better)
            gbcols = c0 + bcols
            best_pval[gbcols] = pval[bcols]
            best_phi[gbcols] = phi[bcols]
            best_f[gbcols] = f_stat[bcols]

    site_idx_ro = _frozen(site_idx, np.int64)
    site_dp_ro = _frozen(site_dp_arr, np.float64)
    pos_ro = _frozen(pos_a, np.int64)

    # Stream bounded chunks when counts are lazy (PairArray) or W_O would exceed _YIELD_CHUNK_TARGET_BYTES.
    chunk_target_bytes = max(1, int(_YIELD_CHUNK_TARGET_BYTES))
    has_depth = depth is not None and isinstance(depth, np.ndarray)
    need_chunk = ((not has_depth) and (not isinstance(counts, np.ndarray))) or (n_samples * m * 8 > chunk_target_bytes)
    if not need_chunk:
        depth_ro = _frozen(depth, np.int32) if has_depth else None
        counts_ro = None if has_depth else _frozen(counts, np.int32)
        for half_bp in windows:
            hbp = int(half_bp)
            W_C, kish, mean_dp = _laplace_site_stats(site_idx_ro, site_dp_ro, float(denom), pos_ro, hbp)
            kish_ro = _frozen(kish, np.float64)
            with bounded_team(n_samples):
                if depth_ro is not None:
                    W_O = _laplace_dp_from_depth(depth_ro, site_idx_ro, kish_ro, pos_ro, hbp)
                else:
                    W_O = _laplace_dp_from_counts(counts_ro, site_idx_ro, kish_ro, pos_ro, hbp)
            _apply_window(0, m, W_O, W_C, mean_dp)
            del W_O, W_C, kish, mean_dp
    else:
        chunk_sites = max(1, chunk_target_bytes // max(1, n_samples * 16))

        def _read_dp_i64(p0: int, p1: int) -> np.ndarray:
            ev = site_idx[p0:p1]
            if has_depth:
                return np.ascontiguousarray(depth[:, ev], dtype=np.int64)
            raw_c = counts[:, ev] if isinstance(counts, np.ndarray) else counts.gather(slice(None), ev)
            out_dp = np.asarray(raw_c[:, :, 0], dtype=np.int64).copy()
            out_dp += raw_c[:, :, 1]
            return out_dp

        for half_bp in windows:
            hbp = int(half_bp)
            W_C_full, kish_full, mean_dp_full = _laplace_site_stats(site_idx_ro, site_dp_ro, float(denom), pos_ro, hbp)
            if hbp <= 0:
                for c0 in range(0, m, chunk_sites):
                    c1 = min(m, c0 + chunk_sites)
                    w_o_f = _read_dp_i64(c0, c1).astype(np.float64)
                    _apply_window(c0, c1, w_o_f, W_C_full[c0:c1], mean_dp_full[c0:c1])
                    del w_o_f
                continue
            inv_scale = 1.0 / (_LAPLACE_SCALE_RATIO * float(hbp))
            chunks = [(c0, min(m, c0 + chunk_sites)) for c0 in range(0, m, chunk_sites)]
            n_chunks = len(chunks)
            bwd_bounds = [np.zeros(n_samples, dtype=np.float64) for _ in range(n_chunks)]
            if n_chunks > 1:
                bwd_state = np.zeros(n_samples, dtype=np.float64)
                for k in range(n_chunks - 1, 0, -1):
                    c0, c1 = chunks[k]
                    bwd_bounds[k] = bwd_state.copy()
                    dx_gap = max(0.0, float(pos_a[c0] - pos_a[c0 - 1]))
                    gap_decay = math.exp(-dx_gap * inv_scale)
                    dp_ch = _read_dp_i64(c0, c1)
                    with bounded_team(n_samples):
                        _laplace_chunk_bwd_exit(
                            _frozen(dp_ch, np.int64),
                            _frozen(pos_a[c0:c1], np.int64),
                            hbp,
                            gap_decay,
                            bwd_state,
                        )
                    del dp_ch
                bwd_bounds[0] = bwd_state.copy()
            fwd_state = np.zeros(n_samples, dtype=np.float64)
            for k, (c0, c1) in enumerate(chunks):
                if c0 > 0:
                    dx = max(0.0, float(pos_a[c0] - pos_a[c0 - 1]))
                    fwd_state *= math.exp(-dx * inv_scale)
                dp_ch = _read_dp_i64(c0, c1)
                with bounded_team(n_samples):
                    w_o_f = _laplace_chunk_with_boundaries(
                        _frozen(dp_ch, np.int64),
                        _frozen(kish_full[c0:c1], np.float64),
                        _frozen(pos_a[c0:c1], np.int64),
                        hbp,
                        fwd_state,
                        bwd_bounds[k],
                    )
                del dp_ch
                _apply_window(c0, c1, w_o_f, W_C_full[c0:c1], mean_dp_full[c0:c1])
                del w_o_f

    def _blend_terms(terms: list[tuple[float, float, np.ndarray]], clamp_upper_one: bool) -> np.ndarray:
        max_s = max(s for s, _, _ in terms)
        weights = np.array([w * math.exp(min(s, 20.0) - min(max_s, 20.0)) for s, w, _ in terms], dtype=np.float64)
        w_sum = float(weights.sum())
        if w_sum <= 0.0:
            return np.ones(K, dtype=np.float64)
        weights /= w_sum
        delta = np.zeros(K, dtype=np.float64)
        for wt, (_, _, rho_v) in zip(weights.tolist(), terms, strict=True):
            delta += wt * (rho_v - 1.0)
        # Noisy-OR combined activation weight: C^1 smooth from 0 at pval >= alpha to 1 at pval <= 0.1 * alpha.
        prod_inactive = 1.0
        for _, w, _ in terms:
            prod_inactive *= 1.0 - w
        w_eff = 1.0 - prod_inactive
        out_v = 1.0 + w_eff * delta
        return np.minimum(out_v, 1.0) if clamp_upper_one else out_v

    loss_rho_map = {gc: _blend_terms(t, clamp_upper_one=True) for gc, t in loss_terms.items()}
    gain_rho_map = {gc: _blend_terms(t, clamp_upper_one=False) for gc, t in gain_terms.items()}

    active_list = sorted(gc for gc, vec in loss_rho_map.items() if float(vec.min()) < 1.0 - 1e-12)
    active_cols = np.asarray(active_list, dtype=np.int64)
    rho_sparse = (
        np.ascontiguousarray(np.column_stack([loss_rho_map[gc] for gc in active_list]), dtype=np.float64)
        if active_list
        else np.ones((K, 0), dtype=np.float64)
    )
    gain_list = sorted(gc for gc, vec in gain_rho_map.items() if float(vec.max()) >= float(gain_rho_min))
    gain_cols = np.asarray(gain_list, dtype=np.int64)
    gain_sparse = (
        np.ascontiguousarray(np.column_stack([gain_rho_map[gc] for gc in gain_list]), dtype=np.float64)
        if gain_list
        else np.ones((K, 0), dtype=np.float64)
    )
    return ComponentYieldEstimate(
        active_sites=active_cols,
        rho_loss=rho_sparse,
        pval=best_pval,
        phi=best_phi,
        f_stat=best_f,
        gain_sites=gain_cols,
        gain_rho=gain_sparse,
    )


@kernel(overloads="f64, f64", cache=True, inline="always", nogil=True)
def _yield_sup_ramp(diff, quantum):
    """C^1 smoothstep carrier-support indicator centered at ``quantum`` (0 for <= 0.5q, 1 for >= 1.5q)."""
    lo = 0.5 * quantum
    if diff <= lo:
        return 0.0
    hi = 1.5 * quantum
    if diff >= hi:
        return 1.0
    u = (diff - lo) / quantum
    return u * u * (3.0 - 2.0 * u)


@kernel(
    overloads=(
        "i64, i8[2]:ro, i64[2]:ro*2, f64[2]:ro*3, b[2]:ro, i32[3]:ro, f64[3]:ro, f64[2]:ro*2,"
        " f64[1]:ro*5, f64*4, i64, f64, b, f64*2, i8[2]"
    ),
    cache=True, nogil=True,
)
def _refit_yield_loss_site(
    j, refit_base, lab0, lab1, pair_mass, mass_first, mass_second, observed, counts, laws, rho, base_prior,
    err, log_e, log_1me, b_alt, b_ref, inverse, eps, allele_misread, release_log_odds, min_supporters,
    loss_threshold, use_bb, conc, lgamma_conc, out,
):
    K = refit_base.shape[0]
    N = lab0.shape[0]
    cur = np.empty(K, dtype=np.int8)
    dep = np.zeros(K, dtype=np.bool_)
    w_dep = np.zeros(K, dtype=np.float64)
    eff_prior = np.zeros(K, dtype=np.float64)
    band = 0.20
    n_dep = 0
    for r in range(K):
        cur[r] = refit_base[r, j]
        wd = _smoothstep_scalar((loss_threshold - rho[r, j]) / band)
        w_dep[r] = wd
        if wd > 0.0:
            dep[r] = True
            n_dep += 1
            if cur[r] >= 0:
                eff_prior[r] = (1.0 - wd) * base_prior[r, j]
    if n_dep == 0:
        for r in range(K):
            out[r, j] = cur[r]
        return

    # Check if all active samples share one read model (err, b_alt, b_ref) and find max_dp / unique rho pairs
    # so Beta-Binomial log-factors can be looked up from tiny O(max_dp) prefix tables instead of calling
    # 6-9 math.lgamma evaluations per sample (F118).
    same_read = use_bb
    e0 = 0.0
    ba0 = 0.5
    br0 = 0.5
    have_read = False
    max_dp = np.int64(0)
    u_rho = np.empty(K, dtype=np.float64)
    f_u = np.empty(K, dtype=np.int64)
    n_u = np.int64(0)
    if use_bb:
        for r in range(K):
            rv = rho[r, j]
            found_u = np.int64(-1)
            for ui in range(n_u):
                if u_rho[ui] == rv:
                    found_u = ui
                    break
            if found_u < 0:
                found_u = n_u
                u_rho[n_u] = rv
                n_u += 1
            f_u[r] = found_u
    pair_slot = np.full((n_u, n_u), -1, dtype=np.int64) if use_bb else np.empty((0, 0), dtype=np.int64)
    n_pair_slots = np.int64(0)
    slot_ulo = np.empty(n_u * n_u, dtype=np.int64) if use_bb else np.empty(0, dtype=np.int64)
    slot_uhi = np.empty(n_u * n_u, dtype=np.int64) if use_bb else np.empty(0, dtype=np.int64)
    if use_bb:
        for n in range(N):
            if not observed[n, j]:
                continue
            a = lab0[n, j]
            c = lab1[n, j]
            if a < 0 or a >= K or c < 0 or c >= K:
                continue
            if not (dep[a] or dep[c]):
                continue
            dp = np.int64(counts[n, j, 0]) + np.int64(counts[n, j, 1])
            if dp > max_dp:
                max_dp = dp
            if same_read:
                if not have_read:
                    e0 = err[n]
                    ba0 = b_alt[n]
                    br0 = b_ref[n]
                    have_read = True
                elif err[n] != e0 or b_alt[n] != ba0 or b_ref[n] != br0:
                    same_read = False
            ua = f_u[a]
            uc = f_u[c]
            if ua != uc:
                lo_u = ua if ua < uc else uc
                hi_u = uc if ua < uc else ua
                if pair_slot[lo_u, hi_u] < 0:
                    pair_slot[lo_u, hi_u] = n_pair_slots
                    slot_ulo[n_pair_slots] = lo_u
                    slot_uhi[n_pair_slots] = hi_u
                    n_pair_slots += 1
    pref_cap = np.int64(0)
    if same_read and have_read and max_dp > 0:
        pref_cap = max_dp if max_dp <= 128 else np.int64(128)
    eq_pref = np.zeros((3, pref_cap + 1), dtype=np.float64) if pref_cap > 0 else np.empty((0, 0), dtype=np.float64)
    pair_pref = (
        np.zeros((n_pair_slots, 5, pref_cap + 1), dtype=np.float64)
        if (pref_cap > 0 and n_pair_slots > 0)
        else np.empty((0, 0, 0), dtype=np.float64)
    )
    slot_ok = np.zeros(n_pair_slots, dtype=np.bool_) if (pref_cap > 0 and n_pair_slots > 0) else np.empty(0, dtype=np.bool_)
    if pref_cap > 0:
        one_me0 = 1.0 - e0
        p_eq = ba0 * one_me0 + br0 * e0
        q_eq = br0 * one_me0 + ba0 * e0
        if p_eq < _PROB_FLOOR:
            p_eq, q_eq = _PROB_FLOOR, 1.0 - _PROB_FLOOR
        elif q_eq < _PROB_FLOOR:
            q_eq, p_eq = _PROB_FLOOR, 1.0 - _PROB_FLOOR
        a_eq = p_eq * conc
        b_eq = q_eq * conc
        for k_i in range(pref_cap):
            fk = float(k_i)
            eq_pref[0, k_i + 1] = eq_pref[0, k_i] + math.log(conc + fk)
            eq_pref[1, k_i + 1] = eq_pref[1, k_i] + math.log(a_eq + fk)
            eq_pref[2, k_i + 1] = eq_pref[2, k_i] + math.log(b_eq + fk)
        for sl in range(n_pair_slots):
            rx = u_rho[slot_ulo[sl]]
            ry = u_rho[slot_uhi[sl]]
            r_max = rx if rx >= ry else ry
            if r_max > 0.0:
                sx = rx / r_max
                sy = ry / r_max
                den10 = sx * ba0 + sy * br0
                if den10 > 0.0:
                    w10 = (sx * ba0) / den10
                    v10 = (sy * br0) / den10
                else:
                    w10, v10 = ba0, br0
                den01 = sy * ba0 + sx * br0
                if den01 > 0.0:
                    w01 = (sy * ba0) / den01
                    v01 = (sx * br0) / den01
                else:
                    w01, v01 = ba0, br0
                s_sum = sx + sy
                inv_eff = ((4.0 * sx * sy) / (s_sum * s_sum)) * inverse
            else:
                w10, v10 = ba0, br0
                w01, v01 = ba0, br0
                inv_eff = inverse
            p10 = w10 * one_me0 + v10 * e0
            q10 = v10 * one_me0 + w10 * e0
            p01 = w01 * one_me0 + v01 * e0
            q01 = v01 * one_me0 + w01 * e0
            if p10 < _PROB_FLOOR:
                p10, q10 = _PROB_FLOOR, 1.0 - _PROB_FLOOR
            elif q10 < _PROB_FLOOR:
                q10, p10 = _PROB_FLOOR, 1.0 - _PROB_FLOOR
            if p01 < _PROB_FLOOR:
                p01, q01 = _PROB_FLOOR, 1.0 - _PROB_FLOOR
            elif q01 < _PROB_FLOOR:
                q01, p01 = _PROB_FLOOR, 1.0 - _PROB_FLOOR
            if inv_eff == 0.0:
                lp10, lq10 = math.log(p10), math.log(q10)
                lp01, lq01 = math.log(p01), math.log(q01)
                for k_i in range(pref_cap):
                    pair_pref[sl, 0, k_i + 1] = 0.0
                    pair_pref[sl, 1, k_i + 1] = pair_pref[sl, 1, k_i] + lp10
                    pair_pref[sl, 2, k_i + 1] = pair_pref[sl, 2, k_i] + lq10
                    pair_pref[sl, 3, k_i + 1] = pair_pref[sl, 3, k_i] + lp01
                    pair_pref[sl, 4, k_i + 1] = pair_pref[sl, 4, k_i] + lq01
                slot_ok[sl] = True
            elif inv_eff >= _BB_LGAMMA_INV_MIN:
                c_eff = 1.0 / inv_eff
                a10 = p10 * c_eff
                b10 = q10 * c_eff
                a01 = p01 * c_eff
                b01 = q01 * c_eff
                for k_i in range(pref_cap):
                    fk = float(k_i)
                    pair_pref[sl, 0, k_i + 1] = pair_pref[sl, 0, k_i] + math.log(c_eff + fk)
                    pair_pref[sl, 1, k_i + 1] = pair_pref[sl, 1, k_i] + math.log(a10 + fk)
                    pair_pref[sl, 2, k_i + 1] = pair_pref[sl, 2, k_i] + math.log(b10 + fk)
                    pair_pref[sl, 3, k_i + 1] = pair_pref[sl, 3, k_i] + math.log(a01 + fk)
                    pair_pref[sl, 4, k_i + 1] = pair_pref[sl, 4, k_i] + math.log(b01 + fk)
                slot_ok[sl] = True

    # Accumulate exact pairwise sufficient statistics and co-carrier adjacency in one O(N) pass so
    # coordinate ascent and tie-conflict checks run in O(K^3) per site (O(M (N + K^3)) total).
    together = np.zeros((K, K), dtype=np.bool_)
    hom_e = np.zeros(K, dtype=np.float64)
    hom_s0 = np.zeros(K, dtype=np.float64)
    hom_s1 = np.zeros(K, dtype=np.float64)
    hom_n = np.zeros(K, dtype=np.int64)
    pair_e = np.zeros((K, K, 2), dtype=np.float64)
    pair_s0 = np.zeros((K, K, 2), dtype=np.float64)
    pair_s1 = np.zeros((K, K, 2), dtype=np.float64)
    pair_n = np.zeros((K, K), dtype=np.int64)
    has_car = np.zeros(K, dtype=np.bool_)
    for n in range(N):
        if not observed[n, j]:
            continue
        a = lab0[n, j]
        c = lab1[n, j]
        if a < 0 or a >= K or c < 0 or c >= K:
            continue
        da = dep[a]
        dc = dep[c]
        if not (da or dc):
            continue
        if da:
            has_car[a] = True
        if dc:
            has_car[c] = True
        ref = np.int64(counts[n, j, 0])
        alt = np.int64(counts[n, j, 1])
        dp = ref + alt
        l00 = alt * log_e[n] + ref * log_1me[n]
        l11 = ref * log_e[n] + alt * log_1me[n]
        used_fast = False
        lg00 = lg01 = lg10 = lg11 = 0.0
        if pref_cap > 0 and 0 < dp <= pref_cap:
            ua = f_u[a]
            uc = f_u[c]
            l_eq = eq_pref[1, alt] + eq_pref[2, ref] - eq_pref[0, dp]
            if ua == uc:
                l10 = l_eq
                l01 = l_eq
                used_fast = True
            else:
                lo_u = ua if ua < uc else uc
                hi_u = uc if ua < uc else ua
                sl = pair_slot[lo_u, hi_u]
                if sl >= 0 and slot_ok[sl]:
                    bb_p = -pair_pref[sl, 0, dp]
                    l_a = pair_pref[sl, 1, alt] + pair_pref[sl, 2, ref] + bb_p
                    l_b = pair_pref[sl, 3, alt] + pair_pref[sl, 4, ref] + bb_p
                    if ua < uc:
                        l10, l01 = l_a, l_b
                    else:
                        l10, l01 = l_b, l_a
                    used_fast = True
            if used_fast:
                top = l00 if l00 >= l11 else l11
                if l10 > top:
                    top = l10
                if l01 > top:
                    top = l01
                if l_eq > top:
                    top = l_eq
                g00 = math.exp(l00 - top)
                g11 = math.exp(l11 - top)
                g10 = math.exp(l10 - top)
                g01 = math.exp(l01 - top)
                g_eq = math.exp(l_eq - top)
                het_scale = 0.5 * (g01 + g10)
                if g_eq > het_scale:
                    het_scale = g_eq
                norm = (g00 + g11) + het_scale
                if norm <= 0.0:
                    g00 = g01 = g10 = g11 = g_eq = 1.0 / 3.0
                else:
                    inv_norm = 1.0 / norm
                    g00 *= inv_norm
                    g11 *= inv_norm
                    g10 *= inv_norm
                    g01 *= inv_norm
                    g_eq *= inv_norm
                q0 = laws[n, j, 0]
                q2 = laws[n, j, 1]
                q1 = 1.0 - (q0 + q2)
                if q1 < 0.0:
                    q1 = 0.0
                bg = (q0 * g00 + q2 * g11) + q1 * g_eq
                c00, c01, c10, c11 = misread_ordered(g00, g01, g10, g11, allele_misread)
                keep = 1.0 - eps
                pm = pair_mass[n, j]
                wb = (1.0 - pm) * bg
                p00 = pm * (keep * c00 + eps * bg) + wb
                p01 = pm * (keep * c01 + eps * bg) + wb
                p10 = pm * (keep * c10 + eps * bg) + wb
                p11 = pm * (keep * c11 + eps * bg) + wb
                lg00 = math.log(p00 if p00 > YIELD_LOG_FLOOR else YIELD_LOG_FLOOR)
                lg01 = math.log(p01 if p01 > YIELD_LOG_FLOOR else YIELD_LOG_FLOOR)
                lg10 = math.log(p10 if p10 > YIELD_LOG_FLOOR else YIELD_LOG_FLOOR)
                lg11 = math.log(p11 if p11 > YIELD_LOG_FLOOR else YIELD_LOG_FLOOR)
        if not used_fast:
            if use_bb and dp > 0:
                if dp <= 24:
                    prod = conc
                    for jj in range(1, dp):
                        prod *= conc + jj
                    bb_depth = -math.log(prod)
                else:
                    bb_depth = lgamma_conc - math.lgamma(dp + conc)
            else:
                bb_depth = 0.0
            lg00, lg01, lg10, lg11 = ordered_yield_mixed_logs(
                ref, alt, err[n], b_alt[n], b_ref[n], inverse, conc, l00, l11, bb_depth,
                rho[a, j], rho[c, j], 0.0, 0.0, laws[n, j, 0], laws[n, j, 1], eps, allele_misread, pair_mass[n, j],
            )
        if a == c:
            dh = lg11 - lg00
            mf = mass_first[n, j]
            hom_e[a] += dh
            hom_n[a] += 1
            hom_s1[a] += mf * _yield_sup_ramp(dh, REFIT_TIE_QUANTUM)
            hom_s0[a] += mf * _yield_sup_ramp(-dh, REFIT_TIE_QUANTUM)
        else:
            if da and dc:
                together[a, c] = True
                together[c, a] = True
            if da:
                mf = mass_first[n, j]
                d0 = lg10 - lg00
                d1 = lg11 - lg01
                pair_e[a, c, 0] += d0
                pair_e[a, c, 1] += d1
                pair_n[a, c] += 1
                pair_s1[a, c, 0] += mf * _yield_sup_ramp(d0, REFIT_TIE_QUANTUM)
                pair_s0[a, c, 0] += mf * _yield_sup_ramp(-d0, REFIT_TIE_QUANTUM)
                pair_s1[a, c, 1] += mf * _yield_sup_ramp(d1, REFIT_TIE_QUANTUM)
                pair_s0[a, c, 1] += mf * _yield_sup_ramp(-d1, REFIT_TIE_QUANTUM)
            if dc:
                ms = mass_second[n, j]
                d0 = lg01 - lg00
                d1 = lg11 - lg10
                pair_e[c, a, 0] += d0
                pair_e[c, a, 1] += d1
                pair_n[c, a] += 1
                pair_s1[c, a, 0] += ms * _yield_sup_ramp(d0, REFIT_TIE_QUANTUM)
                pair_s0[c, a, 0] += ms * _yield_sup_ramp(-d0, REFIT_TIE_QUANTUM)
                pair_s1[c, a, 1] += ms * _yield_sup_ramp(d1, REFIT_TIE_QUANTUM)
                pair_s0[c, a, 1] += ms * _yield_sup_ramp(-d1, REFIT_TIE_QUANTUM)

    active = np.zeros(K, dtype=np.bool_)
    n_act = 0
    for r in range(K):
        if dep[r] and has_car[r]:
            active[r] = True
            n_act += 1
    if n_act == 0:
        for r in range(K):
            out[r, j] = cur[r]
        return

    sup_floor = float(min_supporters) - 0.5
    frozen = np.zeros(K, dtype=np.bool_)
    in_conflict = np.zeros(K, dtype=np.bool_)
    gain = np.zeros(K, dtype=np.float64)
    want = np.empty(K, dtype=np.int8)
    tied = np.empty(K, dtype=np.int64)
    for _ in range(2 * n_act + 2):
        best_gain = 0.0
        for r in range(K):
            gain[r] = 0.0
            want[r] = cur[r]
            if not active[r] or frozen[r]:
                continue
            e1, s0m, s1m, _n_sc = _yield_row_evidence_stats(
                r, hom_e, hom_s0, hom_s1, hom_n, pair_e, pair_s0, pair_s1, pair_n, cur, K,
            )
            b0 = refit_base[r, j]
            pr = eff_prior[r]
            if cur[r] == 0:
                # Departing base 0 pays pr; returning to base 1 regains pr; fill has pr == 0.
                net = (e1 - pr) if b0 == 0 else ((e1 + pr) if b0 == 1 else e1)
                need_sup = (b0 != 1) or (pr == 0.0)
                if net > REFIT_TIE_QUANTUM and ((not need_sup) or s1m >= sup_floor):
                    gain[r] = net
                    want[r] = 1
            elif cur[r] == 1:
                net = (-e1 - pr) if b0 == 1 else ((-e1 + pr) if b0 == 0 else -e1)
                need_sup = (b0 != 0) or (pr == 0.0)
                if net > REFIT_TIE_QUANTUM and ((not need_sup) or s0m >= sup_floor):
                    gain[r] = net
                    want[r] = 0
            else:
                if e1 >= release_log_odds and e1 > REFIT_TIE_QUANTUM and s1m >= sup_floor:
                    gain[r] = e1
                    want[r] = 1
                elif -e1 >= release_log_odds and -e1 > REFIT_TIE_QUANTUM and s0m >= sup_floor:
                    gain[r] = -e1
                    want[r] = 0
            if gain[r] > best_gain:
                best_gain = gain[r]
        if best_gain <= REFIT_TIE_QUANTUM:
            break
        n_tied = 0
        for r in range(K):
            if active[r] and (not frozen[r]) and want[r] != cur[r] and (best_gain - gain[r]) <= REFIT_TIE_QUANTUM:
                tied[n_tied] = r
                n_tied += 1
        if n_tied == 1:
            cur[tied[0]] = want[tied[0]]
            continue
        for i in range(n_tied):
            in_conflict[tied[i]] = False
        for i in range(n_tied):
            ri = tied[i]
            for i2 in range(i + 1, n_tied):
                rj = tied[i2]
                if together[ri, rj]:
                    in_conflict[ri] = True
                    in_conflict[rj] = True
        for i in range(n_tied):
            r = tied[i]
            if in_conflict[r]:
                cur[r] = -1
                frozen[r] = True
            else:
                cur[r] = want[r]

    # P8-05: synchronous monotone fixed-point release withholding with continuous prior & supporter attenuation (D08-23).
    next_col = np.empty(K, dtype=np.int8)
    for _ in range(n_act + 1):
        changed = False
        for r in range(K):
            next_col[r] = cur[r]
        for r in range(K):
            if not active[r] or frozen[r]:
                continue
            if cur[r] < 0:
                next_col[r] = -1
                continue
            b0 = refit_base[r, j]
            keep_base = b0 >= 0 and cur[r] == b0
            e1, s0m, s1m, n_sc = _yield_row_evidence_stats(
                r, hom_e, hom_s0, hom_s1, hom_n, pair_e, pair_s0, pair_s1, pair_n, cur, K,
            )
            wd = w_dep[r]
            if n_sc == 0 and (not keep_base or wd >= 1.0):
                next_col[r] = -1
                changed = True
                continue
            pr = eff_prior[r]
            e_signed = e1 if cur[r] == 1 else -e1
            s_signed = s1m if cur[r] == 1 else s0m
            if keep_base:
                # Attenuate the release-odds, tie-quantum and supporter deficits by w_dep so base-called
                # cells hold smoothly as w_dep -> 0+ (zero rho = loss_threshold -> loss_threshold - eps cliff)
                # while matching flat-prior FR10 identically at w_dep == 1.0 (D08-23 / M8).
                base_sup = sup_floor if sup_floor > 0.0 else 0.0
                keep_credit = pr if pr > 0.0 else (1.0 - wd) * release_log_odds
                tie_credit = pr if pr > 0.0 else (1.0 - wd) * REFIT_TIE_QUANTUM
                keep_call = (
                    wd * (release_log_odds - e_signed) <= keep_credit
                    and wd * (REFIT_TIE_QUANTUM - e_signed) < tie_credit
                    and wd * (sup_floor - s_signed) <= (1.0 - wd) * base_sup
                )
            else:
                signed_pr = -pr if b0 >= 0 else 0.0
                post = e_signed + signed_pr
                keep_call = post >= release_log_odds and post > REFIT_TIE_QUANTUM and s_signed >= sup_floor
            if not keep_call:
                next_col[r] = -1
                changed = True
        for r in range(K):
            cur[r] = next_col[r]
        if not changed:
            break
    for r in range(K):
        out[r, j] = cur[r]

@kernel(
    overloads="i64, f64[1]*3, i64[1], f64[3]*3, i64[2], i8[1], i64",
    cache=True, inline="always", nogil=True,
)
def _yield_row_evidence_stats(r, hom_e, hom_s0, hom_s1, hom_n, pair_e, pair_s0, pair_s1, pair_n, cur, K):
    """(ev1, sup0 mass, sup1 mass, scoring carriers) of depressed founder r in O(K) from per-site sufficient stats."""
    e1 = hom_e[r]
    s0m = hom_s0[r]
    s1m = hom_s1[r]
    n_sc = hom_n[r]
    for p in range(K):
        if p == r:
            continue
        ap = cur[p]
        if ap < 0:
            continue
        pn = pair_n[r, p]
        if pn == 0:
            continue
        e1 += pair_e[r, p, ap]
        s0m += pair_s0[r, p, ap]
        s1m += pair_s1[r, p, ap]
        n_sc += pn
    return e1, s0m, s1m, n_sc


@kernel(
    overloads=(
        "i8[2]:ro, i64[2]:ro, i64[2]:ro, f64[2]:ro*3, b[2]:ro, i32[3]:ro, f64[3]:ro, f64[2]:ro*2, f64[1]:ro*5, "
        "f64*4, i64, f64"
    ),
    cache=True, parallel=True, nogil=True,
)
def _refit_yield_loss_kernel(
    refit_base,
    lab0,
    lab1,
    pair_mass,
    mass_first,
    mass_second,
    observed,
    counts,
    laws,
    rho,
    base_prior,
    err,
    log_e,
    log_1me,
    b_alt,
    b_ref,
    inverse,
    eps,
    allele_misread,
    release_log_odds,
    min_supporters,
    loss_threshold,
):
    """Re-evaluate depressed-yield founders (rho[r, j] < loss_threshold) under ordered read-yield GLs with
    continuous C^1 prior attenuation across [loss_threshold - 0.20, loss_threshold] (D08-23)."""
    K, M = refit_base.shape
    out = np.empty((K, M), dtype=np.int8)
    use_bb = inverse >= _BB_LGAMMA_INV_MIN
    conc = 1.0 / inverse if use_bb else 0.0
    lgamma_conc = math.lgamma(conc) if use_bb else 0.0

    for j in prange(M):
        _refit_yield_loss_site(
            np.int64(j), refit_base, lab0, lab1, pair_mass, mass_first, mass_second, observed, counts, laws, rho,
            base_prior, err, log_e, log_1me, b_alt, b_ref, inverse, eps, allele_misread, release_log_odds,
            min_supporters, loss_threshold, use_bb, conc, lgamma_conc, out,
        )
    return out


def refit_yield_loss(
    released_base: np.ndarray,
    inference_base: np.ndarray,
    panel_kept: np.ndarray,
    labels: np.ndarray,
    pair_mass: np.ndarray,
    observed: np.ndarray,
    counts: np.ndarray,
    site_indices: np.ndarray,
    cohort,
    yield_sites: np.ndarray,
    yield_rho: np.ndarray,
    error: np.ndarray,
    het: np.ndarray,
    inverse: float,
    epsilon: float,
    allele_misread: float,
    min_supporters: int,
    *,
    mass_first: np.ndarray | None = None,
    mass_second: np.ndarray | None = None,
    excluded_rows=(),
    skip_ev_sites=(),
    skip_sorted: bool = False,
    loss_threshold: float = YIELD_LOSS_THRESHOLD,
    prior_penalties: np.ndarray | None = None,
    sample_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Loss-only founder refit at F-test-active sites not gated by Front-1A ``site_miss`` (D08-23).

    Returns ``(new_released, new_inference)``. Founders with ``rho < loss_threshold`` transition smoothly from their
    primary refit prior (``prior_penalties``, default ``RELEASE_LOG_ODDS``) at ``rho = loss_threshold`` down to a flat
    prior at ``rho <= loss_threshold - 0.20``, eliminating the ``rho = 0.70`` cliff while preserving intact founders
    (``rho >= loss_threshold``) and exact flat-prior FR10 on strong deletions. Optional ``sample_weights`` float64[N]
    weights carrier masses continuously by ``1 - contamination_weight``.
    """
    y_sites = np.asarray(yield_sites, dtype=np.int64)
    y_rho = np.asarray(yield_rho, dtype=np.float64)
    if len(y_sites) == 0 or released_base.shape[0] == 0 or labels.shape[0] == 0:
        return released_base, inference_base

    has_loss = y_rho.min(axis=0) < float(loss_threshold)
    if len(skip_ev_sites):
        skip_arr = np.asarray(skip_ev_sites, dtype=np.int64)
        if not skip_sorted and skip_arr.size > 1 and bool(np.any(skip_arr[1:] < skip_arr[:-1])):
            skip_arr = np.sort(skip_arr)
        ev_cols = np.asarray(site_indices, dtype=np.int64)[y_sites]
        pos = np.searchsorted(skip_arr, ev_cols, side="left")
        in_skip = pos < len(skip_arr)
        in_skip[in_skip] = skip_arr[pos[in_skip]] == ev_cols[in_skip]
        has_loss = has_loss & ~in_skip
    eligible = np.flatnonzero(has_loss)
    if len(eligible) == 0:
        return released_base, inference_base

    flag_cols = y_sites[eligible]
    flag_ev = np.asarray(site_indices, dtype=np.int64)[flag_cols]
    # Support compact per-active-site sample arrays (shape [..., len(y_sites)]) alongside full [..., L] arrays.
    packed_active = observed.shape[1] == len(y_sites) and len(y_sites) < released_base.shape[1]
    sample_cols = eligible if packed_active else flag_cols
    excl_arr = np.asarray(excluded_rows)
    excl_sel = (
        excl_arr.reshape(-1)
        if excl_arr.dtype == np.bool_
        else excl_arr.astype(np.int64).reshape(-1)
    ) if excl_arr.size else None

    sw = None if sample_weights is None else np.clip(np.asarray(sample_weights, dtype=np.float64), 0.0, 1.0)
    mf_arr = pair_mass if mass_first is None else mass_first
    ms_arr = pair_mass if mass_second is None else mass_second
    err_f, log_e, log_1me, b_alt, b_ref = sample_read_scalars(error, het)
    kept_arr = np.asarray(panel_kept, dtype=np.bool_)
    new_released = np.array(released_base, dtype=np.int8, copy=True)
    new_inference = np.array(inference_base, dtype=np.int8, copy=True)
    is_dense_counts = isinstance(counts, np.ndarray)
    n_samples = observed.shape[0]
    n_elig = len(flag_cols)
    # Chunk over eligible active sites to keep obs/laws/counts + frozen carrier copies within _YIELD_REFIT_CHUNK_BYTES.
    chunk_m = max(1, max(1, int(_YIELD_REFIT_CHUNK_BYTES)) // max(1, n_samples * 80))
    thr = float(loss_threshold)
    for s0 in range(0, n_elig, chunk_m):
        s1 = min(n_elig, s0 + chunk_m)
        fc = flag_cols[s0:s1]
        fe = flag_ev[s0:s1]
        sc = sample_cols[s0:s1]
        el = eligible[s0:s1]
        obs_sub = np.array(observed[:, sc], dtype=np.bool_, copy=True)
        if excl_sel is not None:
            obs_sub[excl_sel] = False
        if sw is not None:
            obs_sub[sw <= 0.0] = False
        laws_sub = np.ascontiguousarray(gather_laws(cohort, fe), dtype=np.float64)
        cnt_sub = np.ascontiguousarray(
            counts[:, fe] if is_dense_counts else counts.gather(slice(None), fe),
            dtype=np.int32,
        )
        rho_sub = np.ascontiguousarray(y_rho[:, el], dtype=np.float64)
        base_sub = released_base[:, fc]
        if prior_penalties is not None:
            bp_sub = np.ascontiguousarray(
                prior_penalties[:, el] if prior_penalties.shape[1] == len(y_sites) else prior_penalties[:, fc],
                dtype=np.float64,
            )
            bp_sub = np.where(np.isfinite(bp_sub), bp_sub, float(RELEASE_LOG_ODDS))
        else:
            bp_sub = np.full(base_sub.shape, float(RELEASE_LOG_ODDS), dtype=np.float64)
        pm_sub = pair_mass[:, sc] if sw is None else pair_mass[:, sc] * sw[:, None]
        mf_sub = mf_arr[:, sc] if sw is None else mf_arr[:, sc] * sw[:, None]
        ms_sub = ms_arr[:, sc] if sw is None else ms_arr[:, sc] * sw[:, None]
        with bounded_team(s1 - s0):
            new_sub = _refit_yield_loss_kernel(
                _frozen(base_sub, np.int8),
                _frozen(labels[:, 0, sc], np.int64),
                _frozen(labels[:, 1, sc], np.int64),
                _frozen(pm_sub, np.float64),
                _frozen(mf_sub, np.float64),
                _frozen(ms_sub, np.float64),
                _frozen(obs_sub, np.bool_),
                _frozen(cnt_sub, np.int32),
                _frozen(laws_sub, np.float64),
                _frozen(rho_sub, np.float64),
                _frozen(bp_sub, np.float64),
                err_f,
                log_e,
                log_1me,
                b_alt,
                b_ref,
                float(inverse),
                float(epsilon),
                float(allele_misread),
                float(RELEASE_LOG_ODDS),
                int(min_supporters),
                thr,
            )
        depressed = rho_sub < thr
        released_sub = np.where(depressed, new_sub, base_sub).astype(np.int8)
        new_released[:, fc] = released_sub
        new_inference[:, fc] = np.where(kept_arr[fc][None, :], released_sub, np.int8(-1)).astype(np.int8)
        del obs_sub, laws_sub, cnt_sub, rho_sub, bp_sub, new_sub, released_sub
    return new_released, new_inference


@kernel(overloads="i64, i64, f64*11", cache=True, inline="always", nogil=True)
def _artefact_genotype_logs(ref, alt, p_het, q_het, log_e, log_1me, inverse, conc, bb_depth, q0, q2, eps, misread):
    """(lg0, lg1, lg2, l0, l1, l2): the cell's robust mixed genotype log-likelihoods (the misread channel and the eps
    cohort-background mixture of the painting's observation law) and its raw read log-likelihoods."""
    l0 = alt * log_e + ref * log_1me
    l2 = ref * log_e + alt * log_1me
    l1 = betabinom_log_pq(alt, ref, p_het, q_het, inverse, conc, bb_depth)
    top = l0
    if l1 > top:
        top = l1
    if l2 > top:
        top = l2
    g0 = math.exp(l0 - top)
    g1 = math.exp(l1 - top)
    g2 = math.exp(l2 - top)
    q1 = max(0.0, 1.0 - q0 - q2)
    bg = q0 * g0 + q1 * g1 + q2 * g2
    t0, t1, t2 = misread_unordered(g0, g1, g2, misread)
    om = 1.0 - eps
    return (
        top + math.log(max(om * t0 + eps * bg, 1e-300)),
        top + math.log(max(om * t1 + eps * bg, 1e-300)),
        top + math.log(max(om * t2 + eps * bg, 1e-300)),
        l0,
        l1,
        l2,
    )


@kernel(overloads="i64, i64, f64*14", cache=True, inline="always", nogil=True)
def _paralog_logs(ref, alt, p_13, q_13, p_23, q_23, inverse, conc, bb_depth, q0, q2, eps, misread, l0, l1, l2):
    """Robust mixed log-likelihoods ``(lg_13, lg_23)`` for 3-copy paralogous dosages (0+1+0 and 0+1+1) with
    independent per-copy ``allele_misread`` (P8-07; exact 0/1-swap equivariant and matches ``_artefact_genotype_logs``)."""
    lp13 = betabinom_log_pq(alt, ref, p_13, q_13, inverse, conc, bb_depth)
    lp23 = betabinom_log_pq(alt, ref, p_23, q_23, inverse, conc, bb_depth)
    top = max(max(lp13, lp23), max(l0, max(l1, l2)))
    g13 = math.exp(lp13 - top)
    g23 = math.exp(lp23 - top)
    g0 = math.exp(l0 - top)
    g1 = math.exp(l1 - top)
    g2 = math.exp(l2 - top)
    q1 = max(0.0, 1.0 - q0 - q2)
    bg = q0 * g0 + q1 * g1 + q2 * g2
    if misread == 0.0:
        t13 = g13
        t23 = g23
    else:
        om = 1.0 - misread
        om2 = om * om
        d2 = misread * misread
        w_stay = om2 * om + 2.0 * d2 * om
        w_swap = 2.0 * misread * om2 + d2 * misread
        w_near = misread * om2
        w_far = om * d2
        t13 = w_near * g0 + w_stay * g13 + w_swap * g23 + w_far * g2
        t23 = w_far * g0 + w_swap * g13 + w_stay * g23 + w_near * g2
    om_e = 1.0 - eps
    return (
        top + math.log(max(om_e * t13 + eps * bg, 1e-300)),
        top + math.log(max(om_e * t23 + eps * bg, 1e-300)),
    )


@kernel(overloads="f64, f64", inline="always", cache=True, nogil=True)
def _logaddexp(a, b):
    if a >= b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


@kernel(
    overloads=(
        "i64, i8[2]:ro, i64[2]:ro*2, i64[1]:ro, f64[2]:ro, i32[3]:ro, f64[3]:ro, i64[1]:ro,"
        " f64[2]:ro, b[1]:ro, f64[2]:ro, f64*3, f64[2]:ro, f64[1]:ro, i64, b, f64*2,"
        " b[2], f64[2]*5"
    ),
    cache=True, nogil=True,
)
def _artefact_withhold_site(
    j, released, lab0, lab1, site_bin, pair_mass, counts, laws, gain_slot, gain_rho, excluded, scalars,
    inverse, eps, allele_misread, grid, thresholds, min_supporters, use_bb, conc, lgamma_conc,
    withheld, llr_a1, sup_a1, llr_par, sup_hom, sup_all,
):
    K = released.shape[0]
    N, n_bins = lab0.shape
    G1 = grid.shape[1]
    carrier_llr = thresholds[0]
    row_llr = thresholds[1]
    site_row_floor = thresholds[2]
    site_sum_llr = thresholds[3]
    gain_rho_min = thresholds[4]
    paralog_hom_llr = thresholds[5]
    paralog_gain_llr = thresholds[6]
    paralog_gain_min = thresholds[7]
    b = site_bin[j]
    if b < 0 or b >= n_bins:
        return
    any_called = False
    for r in range(K):
        if released[r, j] >= 0:
            any_called = True
            break
    if not any_called:
        return
    a1_acc = np.zeros((K, G1), dtype=np.float64)
    a1_sup = np.zeros((K, G1), dtype=np.float64)
    par_acc = np.zeros(K, dtype=np.float64)
    par_sh = np.zeros(K, dtype=np.float64)
    par_sa = np.zeros(K, dtype=np.float64)
    for n in range(N):
        if excluded[n]:
            continue
        ref = np.int64(counts[n, j, 0])
        alt = np.int64(counts[n, j, 1])
        dp = ref + alt
        if dp <= 0:
            continue
        a = lab0[n, b]
        c = lab1[n, b]
        if a < 0 or a >= K or c < 0 or c >= K:
            continue
        xa = released[a, j]
        xc = released[c, j]
        if xa < 0 or xc < 0:
            continue
        pm = pair_mass[n, b]
        if pm <= 0.0:
            continue
        q0 = laws[n, j, 0]
        q2 = laws[n, j, 1]
        bb_d = (lgamma_conc - math.lgamma(dp + conc)) if use_bb else 0.0
        lg0, lg1, lg2, l0, l1, l2 = _artefact_genotype_logs(
            ref, alt, scalars[n, 2], scalars[n, 3], scalars[n, 0], scalars[n, 1],
            inverse, conc, bb_d, q0, q2, eps, allele_misread,
        )
        g_base = xa + xc
        lb = lg0 if g_base == 0 else (lg1 if g_base == 1 else lg2)
        if a == c:
            # H_A1 on a homozygous carrier: the flipped allele reads as genotype 2 (1 - x), the homozygote
            # dropping back to 2 x at rate h = DROPOUT_HOM_FACTOR * m.
            l_alt = lg2 if xa == 0 else lg0
            for g in range(G1):
                d = _logaddexp(grid[3, g] + l_alt, grid[2, g] + lb) - lb
                a1_acc[a, g] += pm * d
                a1_sup[a, g] += pm * _yield_sup_ramp(d, carrier_llr)
            # H_par on a homozygous carrier: allele fraction 1/2.
            dpar = lg1 - lb
            par_acc[a] += pm * dpar
            sp = pm * _yield_sup_ramp(dpar, carrier_llr)
            par_sh[a] += sp
            par_sa[a] += sp
            continue
        lg_13, lg_23 = _paralog_logs(
            ref, alt, scalars[n, 4], scalars[n, 5], scalars[n, 6], scalars[n, 7],
            inverse, conc, bb_d, q0, q2, eps, allele_misread, l0, l1, l2,
        )
        for side in range(2):
            r = a if side == 0 else c
            xr = xa if side == 0 else xc
            xp = xc if side == 0 else xa
            if xr == xp:
                # Predicted homozygote 2 x_p: the flip makes a heterozygote whose flipped allele drops out at m.
                for g in range(G1):
                    d = _logaddexp(grid[1, g] + lg1, grid[0, g] + lb) - lb
                    a1_acc[r, g] += pm * d
                    a1_sup[r, g] += pm * _yield_sup_ramp(d, carrier_llr)
            else:
                # Predicted heterozygote: the flip makes the homozygote 2 x_p (a wrong-partner flip).
                l_flip = lg0 if xp == 0 else lg2
                d = l_flip - lb
                sp_d = pm * _yield_sup_ramp(d, carrier_llr)
                for g in range(G1):
                    a1_acc[r, g] += pm * d
                    a1_sup[r, g] += sp_d
            l_par = lg_13 if xp == 0 else lg_23
            dpar = l_par - lb
            par_acc[r] += pm * dpar
            sp_p = pm * _yield_sup_ramp(dpar, carrier_llr)
            par_sa[r] += sp_p
            if xr == xp:
                par_sh[r] += sp_p

    # D08-24: Temperature-calibrated smoothmax (beta = 2.0) over DROPOUT_RATE_GRID (C^inf, strictly <= max_g a1_acc so
    # zero null FPR inflation, max penalty log(G1) / 2.0 instead of log(G1)), posterior-weighted continuous supporters
    # with single-division normalization, and C^1 smoothstep row admission into the pooled site_sum.
    beta = 2.0
    log_g1 = math.log(float(G1))
    grid_w = np.zeros((K, G1), dtype=np.float64)
    row_w = np.zeros(K, dtype=np.float64)
    site_sum = 0.0
    site_sup = 0.0
    n_pos_w = 0
    for r in range(K):
        if released[r, j] < 0:
            continue
        m_top = a1_acc[r, 0]
        for g in range(1, G1):
            if a1_acc[r, g] > m_top:
                m_top = a1_acc[r, g]
        sum_exp = 0.0
        sup_num = 0.0
        for g in range(G1):
            ew = math.exp(beta * (a1_acc[r, g] - m_top))
            grid_w[r, g] = ew
            sum_exp += ew
            sup_num += ew * a1_sup[r, g]
        lse = m_top + (math.log(sum_exp) - log_g1) / beta
        llr_val = lse if lse > 0.0 else 0.0
        inv_sum = 1.0 / sum_exp if sum_exp > 0.0 else (1.0 / float(G1))
        for g in range(G1):
            grid_w[r, g] = grid_w[r, g] * inv_sum
        exp_sup = (sup_num / sum_exp) if sum_exp > 0.0 else 0.0
        llr_a1[r, j] = llr_val
        sup_a1[r, j] = exp_sup
        llr_par[r, j] = par_acc[r]
        sup_hom[r, j] = par_sh[r]
        sup_all[r, j] = par_sa[r]
        wr = _smoothstep_scalar(llr_val - site_row_floor) * _smoothstep_scalar((exp_sup - 0.5) / 0.5)
        row_w[r] = wr
        if wr > 0.0:
            site_sum += wr * llr_val
            site_sup += wr * exp_sup
            n_pos_w += 1
    # Smooth pairwise overlap adjustment weighted by row_w[a] * row_w[c] using posterior grid weights.
    if n_pos_w >= 2:
        for n in range(N):
            a, c = lab0[n, b], lab1[n, b]
            if excluded[n] or a == c or a < 0 or c < 0 or a >= K or c >= K:
                continue
            w_ac = row_w[a] * row_w[c]
            pm = pair_mass[n, b]
            if w_ac <= 0.0 or pm <= 0.0:
                continue
            ref, alt = np.int64(counts[n, j, 0]), np.int64(counts[n, j, 1])
            dp = ref + alt
            if dp <= 0:
                continue
            bb_d = (lgamma_conc - math.lgamma(dp + conc)) if use_bb else 0.0
            lg0, lg1, lg2, _, _, _ = _artefact_genotype_logs(
                ref, alt, scalars[n, 2], scalars[n, 3], scalars[n, 0], scalars[n, 1],
                inverse, conc, bb_d, laws[n, j, 0], laws[n, j, 1], eps, allele_misread,
            )
            xa, xc = released[a, j], released[c, j]
            if xa == xc:
                lb = lg0 if xa == 0 else lg2
                da = 0.0
                dc = 0.0
                for g in range(G1):
                    dg = _logaddexp(grid[1, g] + lg1, grid[0, g] + lb) - lb
                    da += grid_w[a, g] * dg
                    dc += grid_w[c, g] * dg
            else:
                da = (lg0 if xc == 0 else lg2) - lg1
                dc = (lg0 if xa == 0 else lg2) - lg1
            avg = 0.5 * (da + dc)
            eff_pm = w_ac * pm
            site_sum -= eff_pm * avg
            site_sup += eff_pm * (
                _yield_sup_ramp(avg, carrier_llr)
                - _yield_sup_ramp(da, carrier_llr)
                - _yield_sup_ramp(dc, carrier_llr)
            )
    min_sup_thr = float(min_supporters) - 0.5
    gain_sup_thr = paralog_gain_min - 0.5
    pooled = site_sum >= site_sum_llr and site_sup >= min_sup_thr
    slot = gain_slot[j]
    for r in range(K):
        if released[r, j] < 0:
            continue
        arm_a = (llr_a1[r, j] >= row_llr and sup_a1[r, j] >= min_sup_thr) or (
            pooled and row_w[r] > 0.0
        )
        arm_b1 = llr_par[r, j] >= paralog_hom_llr and sup_hom[r, j] >= min_sup_thr
        arm_b2 = (
            slot >= 0
            and gain_rho[r, slot] >= gain_rho_min
            and llr_par[r, j] >= paralog_gain_llr
            and sup_all[r, j] >= gain_sup_thr
        )
        if arm_a or arm_b1 or arm_b2:
            withheld[r, j] = True

@kernel(
    overloads=(
        "i8[2]:ro, i64[2]:ro, i64[2]:ro, i64[1]:ro, f64[2]:ro, i32[3]:ro, f64[3]:ro, i64[1]:ro, f64[2]:ro, "
        "b[1]:ro, f64[2]:ro, f64*3, f64[2]:ro, f64[1]:ro, i64"
    ),
    cache=True, parallel=True, nogil=True,
)
def _artefact_withhold_kernel(
    released, lab0, lab1, site_bin, pair_mass, counts, laws, gain_slot, gain_rho, excluded, scalars,
    inverse, eps, allele_misread, grid, thresholds, min_supporters,
):
    """Per called founder cell (r, j) of one site tile: the H_A1 dropout LLR and supporters, the H_par paralog LLR
    and supporters, and the withholding decision (M-B16). Parallel over sites; samples summed in fixed 0..N-1 order.

    ``scalars`` [N, 10]: log e, log(1 - e), p_het, q_het, p_13, q_13, p_23, q_23 (and two unused columns);
    ``thresholds``: ARTEFACT_CARRIER_LLR, DROPOUT_ROW_LLR, DROPOUT_SITE_ROW_FLOOR, DROPOUT_SITE_SUM_LLR,
    COPY_GAIN_RHO_MIN, PARALOG_HOM_LLR, PARALOG_GAIN_LLR, PARALOG_GAIN_MIN_SUPPORTERS, unused.
    """
    K, T = released.shape
    use_bb = inverse >= _BB_LGAMMA_INV_MIN
    conc = 1.0 / inverse if use_bb else 0.0
    lgamma_conc = math.lgamma(conc) if use_bb else 0.0

    withheld = np.zeros((K, T), dtype=np.bool_)
    llr_a1 = np.zeros((K, T), dtype=np.float64)
    sup_a1 = np.zeros((K, T), dtype=np.float64)
    llr_par = np.zeros((K, T), dtype=np.float64)
    sup_hom = np.zeros((K, T), dtype=np.float64)
    sup_all = np.zeros((K, T), dtype=np.float64)

    for j in prange(T):
        _artefact_withhold_site(
            np.int64(j), released, lab0, lab1, site_bin, pair_mass, counts, laws, gain_slot, gain_rho, excluded,
            scalars, inverse, eps, allele_misread, grid, thresholds, min_supporters, use_bb, conc, lgamma_conc,
            withheld, llr_a1, sup_a1, llr_par, sup_hom, sup_all,
        )
    return withheld, llr_a1, sup_a1, llr_par, sup_hom, sup_all


def withhold_artefact_alleles(
    released: np.ndarray,
    panel_kept: np.ndarray,
    lab0: np.ndarray,
    lab1: np.ndarray,
    site_bin: np.ndarray,
    bin_masses: np.ndarray,
    counts,
    site_indices: np.ndarray,
    cohort,
    gain_sites: np.ndarray,
    gain_rho: np.ndarray,
    error: np.ndarray,
    het: np.ndarray,
    inverse: float,
    epsilon: float,
    allele_misread: float,
    min_supporters: int,
    *,
    excluded_rows=(),
    sample_weights: np.ndarray | None = None,
    return_stats: bool = False,
):
    """Release unknown every called founder cell that allelic dropout (H_A1) or a copy gain / paralog (H_par)
    explains better than its call (M-B16, 4.45; module docstring).

    ``released`` int8[K, L]: the published calls after the primary refit, withhold_unidentified and FR10;
    ``panel_kept`` bool[L]; ``lab0``/``lab1`` int[N, B]: the painting's released singleton founder rows per bin;
    ``site_bin`` int[L]: each panel column's bin (outside [0, B): never scored); ``bin_masses`` float[N, B] or
    [N, B, 3]: the posterior mass of each sample's carrier pair per bin ([..., 0]); ``counts`` int32[N, L_ev, 2] or a
    PairArray; ``site_indices`` int[L]: the columns' evidence sites; ``cohort``: the per-sample dosage laws (q0, q2)
    read through ``gather_laws``; ``gain_sites``/``gain_rho``: the copy-gain channel of estimate_component_yields
    (empty: arm B2 off); ``error``/``het``/``inverse``: the per-sample read model; ``epsilon``/``allele_misread``: the
    painting's observation law. ``excluded_rows``: sample indices or bool[N] mask never read. Site-miss classes are
    deliberately not skipped (W0-P4: FR09 classed most artefact sites as conversion while the refit still mis-called
    them). Returns (new_released, new_inference, withheld bool[K, L]) and, with ``return_stats``, a dict of the
    float64[K, L] statistics ``llr_a1``, ``sup_a1``, ``llr_par``, ``sup_hom``, ``sup_all``.
    """
    rel = np.ascontiguousarray(released, dtype=np.int8)
    K, L = rel.shape
    n_samples = int(np.asarray(lab0).shape[0])
    kept = np.asarray(panel_kept, dtype=np.bool_)
    withheld = np.zeros((K, L), dtype=np.bool_)
    stats = (
        {name: np.zeros((K, L), dtype=np.float64) for name in ("llr_a1", "sup_a1", "llr_par", "sup_hom", "sup_all")}
        if return_stats
        else None
    )
    if K and L and n_samples:
        excluded = np.zeros(n_samples, dtype=np.bool_)
        excl_arr = np.asarray(excluded_rows)
        if excl_arr.size:
            if excl_arr.dtype == np.bool_:
                excluded |= excl_arr.reshape(-1)
            else:
                excluded[excl_arr.astype(np.int64).reshape(-1)] = True
        masses = np.asarray(bin_masses, dtype=np.float64)
        if masses.ndim == 3:
            masses = masses[:, :, 0]
        if sample_weights is not None:
            sw = np.clip(np.asarray(sample_weights, dtype=np.float64), 0.0, 1.0)
            masses = masses * sw[:, None]
            excluded = excluded | (sw <= 0.0)
        err_f, log_e, log_1me, b_alt, b_ref = sample_read_scalars(error, het)
        one_me = 1.0 - err_f
        w13 = b_alt / (b_alt + 2.0 * b_ref)
        w23 = (2.0 * b_alt) / (2.0 * b_alt + b_ref)
        scalars = np.zeros((n_samples, 10), dtype=np.float64)
        scalars[:, 0] = log_e
        scalars[:, 1] = log_1me
        scalars[:, 2] = b_alt * one_me + b_ref * err_f
        scalars[:, 3] = b_ref * one_me + b_alt * err_f
        scalars[:, 4] = w13 * one_me + (1.0 - w13) * err_f
        scalars[:, 5] = (1.0 - w13) * one_me + w13 * err_f
        scalars[:, 6] = w23 * one_me + (1.0 - w23) * err_f
        scalars[:, 7] = (1.0 - w23) * one_me + w23 * err_f
        rates = np.asarray(DROPOUT_RATE_GRID, dtype=np.float64)
        hom = float(DROPOUT_HOM_FACTOR) * rates
        grid = np.ascontiguousarray(np.vstack((np.log(rates), np.log1p(-rates), np.log(hom), np.log1p(-hom))))
        thresholds = np.array(
            [
                ARTEFACT_CARRIER_LLR, DROPOUT_ROW_LLR, DROPOUT_SITE_ROW_FLOOR, DROPOUT_SITE_SUM_LLR, COPY_GAIN_RHO_MIN,
                PARALOG_HOM_LLR, PARALOG_GAIN_LLR, float(PARALOG_GAIN_MIN_SUPPORTERS), 0.0,
            ],
            dtype=np.float64,
        )
        g_sites = np.asarray(gain_sites, dtype=np.int64).reshape(-1)
        g_rho = np.asarray(gain_rho, dtype=np.float64).reshape(K, len(g_sites)) if len(g_sites) else np.ones((K, 1))
        gain_slot_all = np.full(L, -1, dtype=np.int64)
        if len(g_sites):
            gain_slot_all[g_sites] = np.arange(len(g_sites), dtype=np.int64)
        lab0_ro = _frozen(lab0, np.int64)
        lab1_ro = _frozen(lab1, np.int64)
        mass_ro = _frozen(masses, np.float64)
        excl_ro = _frozen(excluded, np.bool_)
        scal_ro = _frozen(scalars, np.float64)
        grid_ro = _frozen(grid, np.float64)
        thr_ro = _frozen(thresholds, np.float64)
        g_rho_ro = _frozen(g_rho, np.float64)
        sb_all = np.asarray(site_bin, dtype=np.int64)
        ev_all = np.asarray(site_indices, dtype=np.int64)
        called_cols = np.flatnonzero((rel >= 0).any(axis=0) & (sb_all >= 0) & (sb_all < lab0_ro.shape[1]))
        tile = int(ARTEFACT_SITE_TILE)
        for t0 in range(0, len(called_cols), tile):
            cols = called_cols[t0:t0 + tile]
            ev = ev_all[cols]
            cnt = counts[:, ev] if isinstance(counts, np.ndarray) else counts.gather(slice(None), ev)
            laws = gather_laws(cohort, ev)
            with bounded_team(len(cols)):
                out = _artefact_withhold_kernel(
                    _frozen(rel[:, cols], np.int8), lab0_ro, lab1_ro, _frozen(sb_all[cols], np.int64), mass_ro,
                    _frozen(cnt, np.int32), _frozen(laws, np.float64), _frozen(gain_slot_all[cols], np.int64),
                    g_rho_ro, excl_ro, scal_ro, float(inverse), float(epsilon), float(allele_misread), grid_ro,
                    thr_ro, int(min_supporters),
                )
            withheld[:, cols] = out[0]
            if return_stats:
                for name, value in zip(("llr_a1", "sup_a1", "llr_par", "sup_hom", "sup_all"), out[1:], strict=True):
                    stats[name][:, cols] = value
            del cnt, laws, out
    new_released = np.where(withheld, np.int8(-1), rel).astype(np.int8)
    new_inference = np.where(kept[None, :], new_released, np.int8(-1)).astype(np.int8)
    if return_stats:
        return new_released, new_inference, withheld, stats
    return new_released, new_inference, withheld
