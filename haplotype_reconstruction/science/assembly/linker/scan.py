"""Within-block sum-product scans of the linker's normal/error-tract model (scaled and log-domain scans).

Each sample is a diploid pair of founder copies inside one block. Between adjacent emission sites both
homologues evolve independently under the shared Li-Stephens copying process (``science.shared.copying``)
at rate ``COPYING_RATE`` per Morgan: with reset probability ``rho = -expm1(-r d)`` across genetic distance
``d`` Morgans, each homologue transitions by ``T = (1 - rho) I + (rho / K) 1 1^T``. The exact diploid
transition ``(T ⊗ T) v`` is applied on unordered pairs ``(a <= b)`` in ``O(K^2)`` time and ``O(K)`` scratch
with strictly non-negative additions (no prefix/suffix subtraction or ``<= 1``-switch truncation):
``c0 * v[a, b] + c1 * (R[a] + R[b]) + c2 * S``, where ``R[a] = sum_b v[a, b]`` and ``S = sum_a R[a]``.

A two-state quality indicator follows a continuous-distance Markov process: in the normal state the pair
emits through its predictive class (``linker.emissions``), in the error state a genotype redrawn from the
cohort's genotype frequencies (the outlier law: 0 in the centred view); ancestry transitions apply in both
states. Each block starts the quality indicator at stationarity and marginalises it at the opposite end;
since ``T`` is symmetric, the backward scan is the exact adjoint of the forward operator.

A scan maps a log prior over ordered founder pairs (S x K^2) at the block's first (forward) or last
(backward) site to the log likelihood of the block's data and the pair at the opposite end, for every
sample. The scaled scan works on 32-sample lanes (vectorised across samples) with O(K) row-sum scratch per
lane; a sample whose numbers leave the safe range is rescored by the log-domain scan of the exact same
model.


Owns the linker scan boundary (AJ06). Must not read files, clocks or
environment, allocate execution resources or publish diagnostics.
Method: docs/methods/assembly.md#linker.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from typing import cast

import numpy as np
from numba import prange

from haplotype_reconstruction.core.kernels import bounded_team, kernel
from haplotype_reconstruction.core.numerics import log_add as _lse2

from ...shared.copying import COPYING_RATE
from ..parameters import (
    LINKER_LANE_WIDTH as _LANE_WIDTH,
)
from ..parameters import (
    LINKER_MAX_LOG_RANGE as _MAX_LOG_RANGE,
)
from ..parameters import (
    LINKER_MIN_ROUND_CELLS as _MIN_ROUND_CELLS,
)
from ..parameters import (
    LINKER_MIN_SCALED_MASS as _MIN_SCALED_MASS,
)


@kernel(overloads="i64[1], f64, i64, f64[1]|none, f64", cache=True, nogil=True)
def _transition_coeffs(positions, rate, founders, morgans, copying_rate):
    """Exact independent diploid Li-Stephens coefficients ``(c0, c1, c2)`` and log coefficients ``(lc0, lc1, lc2)``.

    Across genetic distance ``d`` Morgans (from ``morgans[i]`` when given, else ``max(1, dx) * rate``) at
    haploid reset rate ``r = copying_rate``, ``rho = -expm1(-r * d)``, ``s = exp(-r * d)``, ``u = rho / K``,
    so ``(T ⊗ T)_{(a,b)->(a',b')} = c0 * delta_{a,a'} delta_{b,b'} + c1 * (delta_{a,a'} + delta_{b,b'}) + c2``
    with ``c0 = s^2``, ``c1 = s * u``, ``c2 = u^2``. At ``d = 0`` or ``K = 1``, ``(c0, c1, c2) = (1, 0, 0)``
    and ``(lc0, lc1, lc2) = (0, -inf, -inf)``.
    """
    n = len(positions) - 1
    c0 = np.empty(n, np.float64)
    c1 = np.empty(n, np.float64)
    c2 = np.empty(n, np.float64)
    lc0 = np.empty(n, np.float64)
    lc1 = np.empty(n, np.float64)
    lc2 = np.empty(n, np.float64)
    inv_k = 1.0 / float(founders)
    log_inv_k = -math.log(float(founders))
    for site in range(n):
        if morgans is not None:
            d = morgans[site]
        else:
            dx = positions[site + 1] - positions[site]
            d = (1.0 if dx < 1 else float(dx)) * rate
        if d < 0.0:
            d = 0.0
        rd = copying_rate * d
        if rd <= 0.0 or founders <= 1:
            c0[site] = 1.0
            c1[site] = 0.0
            c2[site] = 0.0
            lc0[site] = 0.0
            lc1[site] = -np.inf
            lc2[site] = -np.inf
        else:
            rho = -math.expm1(-rd)
            if rho <= 0.0:
                c0[site] = 1.0
                c1[site] = 0.0
                c2[site] = 0.0
                lc0[site] = 0.0
                lc1[site] = -np.inf
                lc2[site] = -np.inf
            else:
                stay_h = math.exp(-rd)
                rk = rho * inv_k
                c0[site] = stay_h * stay_h
                c1[site] = stay_h * rk
                c2[site] = rk * rk
                log_rk = math.log(rho) + log_inv_k
                lc0[site] = -2.0 * rd
                lc1[site] = -rd + log_rk
                lc2[site] = 2.0 * log_rk
    return c0, c1, c2, lc0, lc1, lc2


def _quality_transitions(positions, fraction, tract_bp):
    """float64[L - 1, 4] exact two-state CTMC transitions (normal->normal, normal->error, error->normal,
    error->error) of each physical interval: exit intensity 1/L_tract, entry intensity p / ((1 - p) L_tract),
    so the stationary error fraction is p and the mean error tract is L_tract bp."""
    distances = np.diff(np.asarray(positions, dtype=np.float64))
    moved = -np.expm1(-distances / ((1.0 - fraction) * tract_bp))
    enter = fraction * moved
    leave = (1.0 - fraction) * moved
    return np.ascontiguousarray(np.column_stack((1 - enter, enter, leave, 1 - leave)))


@kernel(overloads="f32[3], i64", cache=True, nogil=True)
def _log_emissions_to_lanes(log_emissions, width):
    """Fuse float32->float64 validity scan, exp, and lane copy into one pass (zero (S, L, C) temporaries; A15-10)."""
    samples, sites, classes = log_emissions.shape
    blocks = (samples + width - 1) // width
    wl = np.ones((blocks, sites, classes, width), np.float64)
    invalid_emission = np.zeros(samples, np.bool_)
    for sample in range(samples):
        block, lane = sample // width, sample % width
        bad = False
        for site in range(sites):
            for f in range(classes):
                v = np.float64(log_emissions[sample, site, f])
                if not np.isfinite(v) or abs(v) > _MAX_LOG_RANGE:
                    bad = True
                    wl[block, site, f, lane] = 1.0
                else:
                    wl[block, site, f, lane] = math.exp(v)
        invalid_emission[sample] = bad
    return wl, invalid_emission


@kernel(
    overloads=(
        "i64, i64, f64[4], b[1], f64[1]*3, f64[2], f64[2], i64, b, u8[2], f64, f64[2], b[1], f64[2]*6, f64[1], "
        "f64[1], f64[2], f64[1]"
    ),
    cache=True, error_model="numpy", nogil=True,
)
def _scan_lane_block(
    block,
    lanes,
    wl,
    invalid_emission,
    c0,
    c1,
    c2,
    quality,
    priors,
    founders,
    backward,
    emission_indices,
    error_fraction,
    result,
    unsafe,
    normal,
    error,
    nxt_normal,
    nxt_error,
    row_n,
    row_e,
    tot_n,
    tot_e,
    vec,
    log_scale,
):
    """Scaled sum-product scan of the first ``lanes`` samples of one lane block.

    Every inner loop runs over the block's lanes (vectorised across samples); per sample the operations,
    operands and their order do not depend on its lane. The normal and error state matrices are symmetric:
    each keeps its upper triangle (pair order), so exact ``(T ⊗ T) v`` uses only ``O(K)`` non-negative row
    sums ``row_n``, ``row_e`` and total sums ``tot_n``, ``tot_e`` with zero subtraction. A sample is unsafe
    (the log-domain scan rescores it) on an invalid emission, a non-finite prior, a prior range above
    _MAX_LOG_RANGE, a non-positive or non-finite scale, or a scaled mass below _MIN_SCALED_MASS. An unsafe
    lane keeps computing values that are never read; logarithms are taken only while a lane is safe.
    vec rows: 0 scale, 1 largest prior.
    """
    sites = wl.shape[1]
    pairs = founders * (founders + 1) // 2
    base = block * wl.shape[3]
    for j in range(lanes):
        sample = base + j
        flag = invalid_emission[sample]
        prior_max, prior_min = -np.inf, np.inf
        if not flag:
            for a in range(founders):
                for b in range(a, founders):
                    prior = priors[sample, a * founders + b]
                    if not np.isfinite(prior):
                        flag = True
                    prior_max = max(prior_max, prior)
                    prior_min = min(prior_min, prior)
            if flag or prior_max - prior_min > _MAX_LOG_RANGE:
                flag = True
        unsafe[sample] = flag
        vec[1, j] = prior_max
    first = sites - 1 if backward else 0
    for j in range(lanes):
        vec[0, j] = 0.0
    k = 0
    for a in range(founders):
        for b in range(a, founders):
            f = emission_indices[first, k]
            for j in range(lanes):
                sample = base + j
                prior = math.exp(priors[sample, a * founders + b] - vec[1, j]) if not unsafe[sample] else 0.0
                n = prior * wl[block, first, f, j]
                e = prior  # outlier law has log emission 0.0 / weight 1.0 in the centred view
                if not backward:
                    n *= 1.0 - error_fraction
                    e *= error_fraction
                normal[k, j] = n
                error[k, j] = e
                # numba's max(scale, n, e): two selects.
                scale = vec[0, j]
                scale = n if n > scale else scale
                scale = e if e > scale else scale
                vec[0, j] = scale
            k += 1
    for j in range(lanes):
        sample = base + j
        scale = vec[0, j]
        if scale <= 0.0 or not np.isfinite(scale):
            unsafe[sample] = True
            log_scale[j] = 0.0
        elif not unsafe[sample]:
            log_scale[j] = vec[1, j] + math.log(scale)
    for p in range(pairs):
        for j in range(lanes):
            n = normal[p, j] / vec[0, j]
            e = error[p, j] / vec[0, j]
            normal[p, j] = n
            error[p, j] = e
            if n < _MIN_SCALED_MASS or (error_fraction > 0.0 and e < _MIN_SCALED_MASS):
                unsafe[base + j] = True
    for step in range(1, sites):
        site = sites - 1 - step if backward else step
        interval = site if backward else site - 1
        nn, ne, en, ee = quality[interval]
        w0, w1, w2 = c0[interval], c1[interval], c2[interval]
        zero_step = w1 == 0.0 and w2 == 0.0
        if not zero_step:
            # Exact row sums and total sum of the full symmetric K x K state matrices (non-negative additions only).
            for a in range(founders):
                for j in range(lanes):
                    row_n[a, j] = 0.0
                    row_e[a, j] = 0.0
            k = 0
            for a in range(founders):
                for j in range(lanes):
                    row_n[a, j] += normal[k, j]
                    row_e[a, j] += error[k, j]
                k += 1
                for b in range(a + 1, founders):
                    for j in range(lanes):
                        vn = normal[k, j]
                        ve = error[k, j]
                        row_n[a, j] += vn
                        row_n[b, j] += vn
                        row_e[a, j] += ve
                        row_e[b, j] += ve
                    k += 1
            for j in range(lanes):
                tot_n[j] = 0.0
                tot_e[j] = 0.0
            for a in range(founders):
                for j in range(lanes):
                    tot_n[j] += row_n[a, j]
                    tot_e[j] += row_e[a, j]
        for j in range(lanes):
            vec[0, j] = 0.0
        k = 0
        for a in range(founders):
            for b in range(a, founders):
                f = emission_indices[site, k]
                for j in range(lanes):
                    if zero_step:
                        hn = w0 * normal[k, j]
                        he = w0 * error[k, j]
                    else:
                        hn = w0 * normal[k, j] + w1 * (row_n[a, j] + row_n[b, j]) + w2 * tot_n[j]
                        he = w0 * error[k, j] + w1 * (row_e[a, j] + row_e[b, j]) + w2 * tot_e[j]
                    if backward:
                        n = nn * hn + ne * he
                        e = en * hn + ee * he
                    else:
                        n = nn * hn + en * he
                        e = ne * hn + ee * he
                    n *= wl[block, site, f, j]
                    # outlier law has log emission 0.0 / weight 1.0 in the centred view
                    nxt_normal[k, j] = n
                    nxt_error[k, j] = e
                    scale = vec[0, j]
                    scale = n if n > scale else scale
                    scale = e if e > scale else scale
                    vec[0, j] = scale
                k += 1
        for j in range(lanes):
            sample = base + j
            scale = vec[0, j]
            if scale <= 0.0 or not np.isfinite(scale):
                unsafe[sample] = True
            elif not unsafe[sample]:
                log_scale[j] += math.log(scale)
        for p in range(pairs):
            for j in range(lanes):
                n = nxt_normal[p, j] / vec[0, j]
                e = nxt_error[p, j] / vec[0, j]
                normal[p, j] = n
                error[p, j] = e
                if n < _MIN_SCALED_MASS or (error_fraction > 0.0 and e < _MIN_SCALED_MASS):
                    unsafe[base + j] = True
    for j in range(lanes):
        sample = base + j
        if not unsafe[sample]:
            k = 0
            for a in range(founders):
                for b in range(a, founders):
                    value = (
                        (1 - error_fraction) * normal[k, j] + error_fraction * error[k, j]
                        if backward
                        else normal[k, j] + error[k, j]
                    )
                    score = math.log(value) + log_scale[j]
                    result[sample, a * founders + b] = result[sample, b * founders + a] = score
                    k += 1


@kernel(
    overloads="i64, i64, f64[4], b[1], f64[1]*3, f64[2], f64[2], i64, b, u8[2], f64, f64[2], b[1]",
    cache=True, parallel=True, error_model="numpy", nogil=True,
)
def _scaled_scan(
    first,
    stop,
    wl,
    invalid_emission,
    c0,
    c1,
    c2,
    quality,
    priors,
    founders,
    backward,
    emission_indices,
    error_fraction,
    result,
    unsafe,
):
    """Scan scores (rows of unsafe samples stay as they are) and unsafe flags of the samples of lane blocks
    first .. stop - 1, written into ``result`` and ``unsafe``; the lane blocks run in parallel."""
    width = wl.shape[3]
    samples = result.shape[0]
    pairs = founders * (founders + 1) // 2
    for block_index in prange(first, stop):
        block = np.int64(block_index)
        lanes = min(width, samples - block * width)
        normal, error = np.empty((pairs, width)), np.empty((pairs, width))
        nxt_normal, nxt_error = np.empty((pairs, width)), np.empty((pairs, width))
        row_n, row_e = np.empty((founders, width)), np.empty((founders, width))
        tot_n, tot_e = np.empty(width), np.empty(width)
        vec, log_scale = np.empty((2, width)), np.empty(width)
        _scan_lane_block(
            block,
            lanes,
            wl,
            invalid_emission,
            c0,
            c1,
            c2,
            quality,
            priors,
            founders,
            backward,
            emission_indices,
            error_fraction,
            result,
            unsafe,
            normal,
            error,
            nxt_normal,
            nxt_error,
            row_n,
            row_e,
            tot_n,
            tot_e,
            vec,
            log_scale,
        )


@kernel(
    overloads="i64, i64, f64[4], b[1], f64[1], f64[2], f64[2], i64, b, u8[2], f64, f64[2], b[1], f64[2]*3",
    cache=True, error_model="numpy", nogil=True,
)
def _scan_lane_block_zero_cm(
    block,
    lanes,
    wl,
    invalid_emission,
    c0,
    quality,
    priors,
    founders,
    backward,
    emission_indices,
    error_fraction,
    result,
    unsafe,
    normal,
    error,
    pair_log_scale,
):
    """Per-pair-scaled SIMD lane scan for pure 0 cM coldspot blocks (c1 == 0, c2 == 0 everywhere; A15-10).

    Because founder pairs never mix across a 0 cM block, scaling ``(normal[k, j], error[k, j])`` independently
    per pair prevents wrong pairs from underflowing below ``_MIN_SCALED_MASS`` relative to the best pair,
    eliminating 100% ``_log_scan`` fallback on coldspot blocks while keeping exact fallback semantics on
    ``invalid_emission``, non-finite or wide-range priors, or single-pair underflow.
    """
    sites = wl.shape[1]
    pairs = founders * (founders + 1) // 2
    base = block * wl.shape[3]
    for j in range(lanes):
        sample = base + j
        flag = invalid_emission[sample]
        prior_max, prior_min = -np.inf, np.inf
        if not flag:
            for a in range(founders):
                for b in range(a, founders):
                    prior = priors[sample, a * founders + b]
                    if not np.isfinite(prior):
                        flag = True
                    prior_max = max(prior_max, prior)
                    prior_min = min(prior_min, prior)
            if flag or prior_max - prior_min > _MAX_LOG_RANGE:
                flag = True
        unsafe[sample] = flag
    first = sites - 1 if backward else 0
    k = 0
    for a in range(founders):
        for b in range(a, founders):
            f = emission_indices[first, k]
            ab = a * founders + b
            for j in range(lanes):
                sample = base + j
                if not unsafe[sample]:
                    pair_log_scale[k, j] = priors[sample, ab]
                    n = wl[block, first, f, j]
                    e = 1.0 if error_fraction > 0.0 else 0.0
                    if not backward:
                        n *= 1.0 - error_fraction
                        e *= error_fraction
                    scale = n if (error_fraction <= 0.0 or n > e) else e
                    if scale <= 0.0 or not np.isfinite(scale):
                        unsafe[sample] = True
                        normal[k, j] = 0.0
                        error[k, j] = 0.0
                    elif error_fraction > 0.0 and (n < _MIN_SCALED_MASS * scale or e < _MIN_SCALED_MASS * scale):
                        unsafe[sample] = True
                        normal[k, j] = 0.0
                        error[k, j] = 0.0
                    elif scale < 1e-50 or scale > 1e50:
                        inv = 1.0 / scale
                        normal[k, j] = n * inv
                        error[k, j] = e * inv
                        pair_log_scale[k, j] += math.log(scale)
                    else:
                        normal[k, j] = n
                        error[k, j] = e
                else:
                    normal[k, j] = 0.0
                    error[k, j] = 0.0
                    pair_log_scale[k, j] = 0.0
            k += 1
    for step in range(1, sites):
        site = sites - 1 - step if backward else step
        interval = site if backward else site - 1
        nn, ne, en, ee = quality[interval]
        w0 = c0[interval]
        for k in range(pairs):
            f = emission_indices[site, k]
            for j in range(lanes):
                sample = base + j
                if unsafe[sample]:
                    continue
                hn = w0 * normal[k, j]
                he = w0 * error[k, j]
                if backward:
                    n = nn * hn + ne * he
                    e = en * hn + ee * he
                else:
                    n = nn * hn + en * he
                    e = ne * hn + ee * he
                n *= wl[block, site, f, j]
                scale = n if (error_fraction <= 0.0 or n > e) else e
                if scale <= 0.0 or not np.isfinite(scale):
                    unsafe[sample] = True
                elif error_fraction > 0.0 and (n < _MIN_SCALED_MASS * scale or e < _MIN_SCALED_MASS * scale):
                    unsafe[sample] = True
                elif scale < 1e-50 or scale > 1e50:
                    inv = 1.0 / scale
                    normal[k, j] = n * inv
                    error[k, j] = e * inv
                    pair_log_scale[k, j] += math.log(scale)
                else:
                    normal[k, j] = n
                    error[k, j] = e
    for j in range(lanes):
        sample = base + j
        if not unsafe[sample]:
            k = 0
            for a in range(founders):
                for b in range(a, founders):
                    value = (
                        (1.0 - error_fraction) * normal[k, j] + error_fraction * error[k, j]
                        if backward
                        else normal[k, j] + error[k, j]
                    )
                    if value <= 0.0 or not np.isfinite(value):
                        unsafe[sample] = True
                        break
                    score = math.log(value) + pair_log_scale[k, j]
                    result[sample, a * founders + b] = result[sample, b * founders + a] = score
                    k += 1
                if unsafe[sample]:
                    break


@kernel(
    overloads="i64, i64, f64[4], b[1], f64[1], f64[2], f64[2], i64, b, u8[2], f64, f64[2], b[1]",
    cache=True, parallel=True, error_model="numpy", nogil=True,
)
def _scaled_scan_zero_cm(
    first,
    stop,
    wl,
    invalid_emission,
    c0,
    quality,
    priors,
    founders,
    backward,
    emission_indices,
    error_fraction,
    result,
    unsafe,
):
    """Parallel per-pair-scaled lane scan for pure 0 cM coldspot blocks (A15-10)."""
    width = wl.shape[3]
    samples = result.shape[0]
    pairs = founders * (founders + 1) // 2
    for block_index in prange(first, stop):
        block = np.int64(block_index)
        lanes = min(width, samples - block * width)
        normal = np.empty((pairs, width))
        error = np.empty((pairs, width))
        pair_log_scale = np.empty((pairs, width))
        _scan_lane_block_zero_cm(
            block,
            lanes,
            wl,
            invalid_emission,
            c0,
            quality,
            priors,
            founders,
            backward,
            emission_indices,
            error_fraction,
            result,
            unsafe,
            normal,
            error,
            pair_log_scale,
        )


@kernel(overloads="f32[3], f64[1]*3, f64[2], f64[2], i64, b, u8[2], f64", cache=True, parallel=True, nogil=True)
def _log_scan(
    log_emissions,
    lc0,
    lc1,
    lc2,
    quality,
    priors,
    founders,
    backward,
    emission_indices,
    error_fraction,
):
    """Exact log-domain scan of the same independent diploid Li-Stephens model (numerical fallback for unsafe
    samples): O(K^2) per site using O(K) row log-sum-exp buffers and zero subtraction."""
    samples, sites, _ = log_emissions.shape
    output = np.full((samples, founders * founders), -np.inf)
    log_quality = np.log(quality)
    lp = math.log(error_fraction) if error_fraction > 0 else -np.inf
    ln = math.log1p(-error_fraction)
    for sample in prange(samples):
        normal = np.empty((founders, founders))
        error = np.empty_like(normal)
        next_normal = np.empty_like(normal)
        next_error = np.empty_like(normal)
        rn = np.empty(founders)
        re = np.empty(founders)
        first = sites - 1 if backward else 0
        k = 0
        for a in range(founders):
            for b in range(a, founders):
                prior = priors[sample, a * founders + b]
                n = prior + np.float64(log_emissions[sample, first, emission_indices[first, k]])
                e = prior  # outlier law has log emission 0.0 / weight 1.0 in the centred view
                if not backward:
                    n += ln
                    e += lp
                normal[a, b] = normal[b, a] = n
                error[a, b] = error[b, a] = e
                k += 1
        for step in range(1, sites):
            site = sites - 1 - step if backward else step
            interval = site if backward else site - 1
            nn, ne, en, ee = log_quality[interval]
            w0, w1, w2 = lc0[interval], lc1[interval], lc2[interval]
            if w1 == -np.inf and w2 == -np.inf:
                # 0 cM interval: skip row/total logaddexp reductions and update pairs in place (A15-10).
                k = 0
                for a in range(founders):
                    for b in range(a, founders):
                        hn = w0 + normal[a, b]
                        he = w0 + error[a, b]
                        if backward:
                            n = _lse2(nn + hn, ne + he)
                            e = _lse2(en + hn, ee + he)
                        else:
                            n = _lse2(nn + hn, en + he)
                            e = _lse2(ne + hn, ee + he)
                        n += np.float64(log_emissions[sample, site, emission_indices[site, k]])
                        normal[a, b] = normal[b, a] = n
                        error[a, b] = error[b, a] = e
                        k += 1
                continue
            tn = -np.inf
            te = -np.inf
            for a in range(founders):
                acc_n = -np.inf
                acc_e = -np.inf
                for b in range(founders):
                    acc_n = _lse2(acc_n, normal[a, b])
                    acc_e = _lse2(acc_e, error[a, b])
                rn[a] = acc_n
                re[a] = acc_e
                tn = _lse2(tn, acc_n)
                te = _lse2(te, acc_e)
            k = 0
            for a in range(founders):
                for b in range(a, founders):
                    hn = _lse2(
                        _lse2(w0 + normal[a, b], w1 + _lse2(rn[a], rn[b])),
                        w2 + tn,
                    )
                    he = _lse2(
                        _lse2(w0 + error[a, b], w1 + _lse2(re[a], re[b])),
                        w2 + te,
                    )
                    if backward:
                        n = _lse2(nn + hn, ne + he)
                        e = _lse2(en + hn, ee + he)
                    else:
                        n = _lse2(nn + hn, en + he)
                        e = _lse2(ne + hn, ee + he)
                    n += np.float64(log_emissions[sample, site, emission_indices[site, k]])
                    # outlier law has log emission 0.0 / weight 1.0 in the centred view
                    next_normal[a, b] = next_normal[b, a] = n
                    next_error[a, b] = next_error[b, a] = e
                    k += 1
            normal, next_normal = next_normal, normal
            error, next_error = next_error, error
        for a in range(founders):
            for b in range(a, founders):
                value = (
                    _lse2(normal[a, b] + ln, error[a, b] + lp)
                    if backward
                    else _lse2(normal[a, b], error[a, b])
                )
                output[sample, a * founders + b] = output[sample, b * founders + a] = value
    return output


def _mutable_c_array(array: np.ndarray, dtype: np.dtype | type) -> np.ndarray:
    """Return a C-contiguous writeable array of ``dtype`` (zero-copy when already matching)."""
    arr = np.asarray(array, dtype=dtype)
    if arr.flags.c_contiguous and arr.flags.writeable:
        return arr
    return np.array(arr, dtype=dtype, order="C", copy=True)


class BlockScans:
    """One block's fixed scan data and its cached zero-prior scores, shared by every gap fit of a batch.

    Built once per block from the block's log emissions (float32[S, L, C], C = 3, 7 or 52 classes), the pair
    codes (uint8[L, K * K]), the emission sites' positions (int64[L], L >= 1) and either a per-bp rate or the
    intervals' genetic distances. Within-block ancestry transitions follow the exact independent diploid
    Li-Stephens model ``T ⊗ T`` at rate ``copying_rate`` (default ``COPYING_RATE`` per Morgan). The error
    emission of a sample at a site is 0 in the centred view (the outlier law).

    ``scan(priors, backward=..., threads=...)`` returns float64[S, K * K] scores. A prior that is the same for
    every pair of a sample (finite) is the zero-prior scan plus that constant; the zero-prior scan of each
    direction is computed once (under the direction's lock) and shared by the concurrent gap fits and
    recursions. Returned arrays are read-only by convention (the cached one is shared). ``threads``: None runs
    all lane blocks in one parallel call on the calling thread's Numba team; a callable (which sizes the team
    and returns its size) is re-read between rounds of that many lane blocks when a lane block is large
    (_MIN_ROUND_CELLS), so a scan running beside another takes up threads its peer frees (lane blocks are
    independent: results do not change).
    """

    def __init__(
        self,
        log_emissions: np.ndarray,
        codes: np.ndarray,
        positions: np.ndarray,
        founders: int,
        rate: float,
        morgans: np.ndarray | None,
        error_fraction: float,
        error_tract_bp: float,
        copying_rate: float = COPYING_RATE,
    ) -> None:
        if log_emissions.shape[1] == 0:
            raise ValueError("a linker block needs at least one emission site")
        if int(founders) < 1:
            raise ValueError("a linker block needs at least one founder")
        self.founders = int(founders)
        self.error_fraction = float(error_fraction)
        self.copying_rate = float(copying_rate)
        self.log_emissions = _mutable_c_array(log_emissions, np.float32)
        upper = np.array([a * self.founders + b for a in range(self.founders) for b in range(a, self.founders)])
        self.emission_indices = _mutable_c_array(codes[:, upper], np.uint8)
        # In an error tract the genotype is redrawn from the cohort (the outlier law): its likelihood in the centred
        # view is sum_g q(g) L~(g) = 1, i.e. log emission 0.0 and weight 1.0 at every site (applied implicitly in
        # _scan_lane_block, _scan_lane_block_zero_cm and _log_scan without materialising constant arrays).
        # Fused float32->float64 validity check, exp, and lane layout transpose avoids three (S, L, C) temporaries.
        self.lane_weights, self.invalid_emission = _log_emissions_to_lanes(self.log_emissions, _LANE_WIDTH)
        positions_arr = _mutable_c_array(positions, np.int64)
        morgans_arr = None if morgans is None else _mutable_c_array(morgans, np.float64)
        self.c0, self.c1, self.c2, self.lc0, self.lc1, self.lc2 = _transition_coeffs(
            positions_arr, float(rate), self.founders, morgans_arr, self.copying_rate
        )
        self._zero_cm = bool(len(self.c1) > 0 and np.all(self.c1 == 0.0) and np.all(self.c2 == 0.0))
        self.quality = _quality_transitions(positions_arr, self.error_fraction, float(error_tract_bp))
        # Rounds of lane blocks are worth it only for scans with a large lane block (see _MIN_ROUND_CELLS).
        self._rounds = len(positions_arr) * (self.founders * (self.founders + 1) // 2) >= _MIN_ROUND_CELLS
        self._fixed: list[np.ndarray | None] = [None, None]
        self._locks = (threading.Lock(), threading.Lock())

    @property
    def samples(self) -> int:
        return int(self.invalid_emission.shape[0])

    def scan(
        self, priors: np.ndarray | None = None, *, backward: bool = False, threads: Callable[[], int] | None = None
    ) -> np.ndarray:
        """float64[S, K * K] log scores of the block given symmetric log pair priors at its entry (None = zero priors).

        ``priors`` must be symmetric across ordered founder pairs (``priors[s, a * K + b] == priors[s, b * K + a]``)
        because both scaled and log scans read only the upper triangle ``a <= b``.
        """
        is_backward = bool(backward)
        if priors is not None and np.all(np.isfinite(priors[:, 0])) and np.all(priors == priors[:, :1]):
            return self.scan(backward=is_backward, threads=threads) + priors[:, :1]
        if priors is None:
            direction = int(is_backward)
            with self._locks[direction]:
                if self._fixed[direction] is None:
                    self._fixed[direction] = self._scan(
                        np.zeros((self.samples, self.founders * self.founders)), is_backward, threads
                    )
                return cast(np.ndarray, self._fixed[direction])
        return self._scan(priors, is_backward, threads)

    def _scan(self, priors, backward, threads=None):
        is_backward = bool(backward)
        priors_arr = _mutable_c_array(priors, np.float64)
        result = np.full((self.samples, self.founders * self.founders), -np.inf)
        unsafe = np.empty(self.samples, dtype=np.bool_)
        blocks = self.lane_weights.shape[0]
        first = 0
        rounds = threads is not None and self._rounds
        while first < blocks:
            stop = min(blocks, first + max(1, int(threads()))) if rounds else blocks
            with bounded_team(stop - first):  # one thread per lane block (116 samples are four blocks)
                if self._zero_cm:
                    _scaled_scan_zero_cm(
                        first,
                        stop,
                        self.lane_weights,
                        self.invalid_emission,
                        self.c0,
                        self.quality,
                        priors_arr,
                        self.founders,
                        is_backward,
                        self.emission_indices,
                        self.error_fraction,
                        result,
                        unsafe,
                    )
                else:
                    _scaled_scan(
                        first,
                        stop,
                        self.lane_weights,
                        self.invalid_emission,
                        self.c0,
                        self.c1,
                        self.c2,
                        self.quality,
                        priors_arr,
                        self.founders,
                        is_backward,
                        self.emission_indices,
                        self.error_fraction,
                        result,
                        unsafe,
                    )
            first = stop
        count = int(np.count_nonzero(unsafe))
        if count:
            selected = slice(None) if count == len(unsafe) else unsafe
            with bounded_team(count):  # one thread per unsafe sample at most
                result[unsafe] = _log_scan(
                    self.log_emissions[selected],
                    self.lc0,
                    self.lc1,
                    self.lc2,
                    self.quality,
                    priors_arr[selected],
                    self.founders,
                    is_backward,
                    self.emission_indices,
                    self.error_fraction,
                )
        return result


__all__ = ["BlockScans"]
