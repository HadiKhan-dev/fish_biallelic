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
    any_safe = False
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
        if not flag:
            any_safe = True
    if not any_safe:
        return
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
            vec[0, j] = 0.0
        elif not unsafe[sample]:
            log_scale[j] = vec[1, j] + math.log(scale)
            vec[0, j] = 1.0 / scale
        else:
            vec[0, j] = 1.0 / scale
    for p in range(pairs):
        for j in range(lanes):
            inv_s = vec[0, j]
            n = normal[p, j] * inv_s
            e = error[p, j] * inv_s
            normal[p, j] = n
            error[p, j] = e
            if n < _MIN_SCALED_MASS or (error_fraction > 0.0 and e < _MIN_SCALED_MASS):
                unsafe[base + j] = True
    any_safe = False
    for j in range(lanes):
        if not unsafe[base + j]:
            any_safe = True
            break
    if not any_safe:
        return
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
                vec[0, j] = 0.0
            elif not unsafe[sample]:
                log_scale[j] += math.log(scale)
                vec[0, j] = 1.0 / scale
            else:
                vec[0, j] = 1.0 / scale
        for p in range(pairs):
            for j in range(lanes):
                inv_s = vec[0, j]
                n = nxt_normal[p, j] * inv_s
                e = nxt_error[p, j] * inv_s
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


@kernel(overloads="f64*2", cache=True, inline="always", nogil=True)
def _lse2_fast(a, b):
    """Exact log-add-exp with branchless cutoff when |a - b| >= 38 (< 0.3 ULP in float64)."""
    if a >= b:
        if a == -np.inf:
            return -np.inf
        d = b - a
        return a if d <= -38.0 else a + math.log1p(math.exp(d))
    d = a - b
    return b if d <= -38.0 else b + math.log1p(math.exp(d))


@kernel(overloads="f64*4", cache=True, inline="always", nogil=True)
def _lse4_fast(a, b, c, d):
    """Exact 4-way log-sum-exp with branchless -38 cutoff."""
    m = a if a >= b else b
    m2 = c if c >= d else d
    if m2 > m:
        m = m2
    if m == -np.inf:
        return -np.inf
    acc = 0.0
    da = a - m
    if da > -38.0:
        acc += 1.0 if da == 0.0 else math.exp(da)
    db = b - m
    if db > -38.0:
        acc += 1.0 if db == 0.0 else math.exp(db)
    dc = c - m
    if dc > -38.0:
        acc += 1.0 if dc == 0.0 else math.exp(dc)
    dd = d - m
    if dd > -38.0:
        acc += 1.0 if dd == 0.0 else math.exp(dd)
    return m if acc == 1.0 else m + math.log(acc)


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
    """Exact scan of the independent diploid Li-Stephens model with dynamic per-step dual-scale linear/log switching.

    Maintains separate log scales ``(scale_n, scale_e)`` for the normal and error channels so tiny error_fraction
    (e.g. ``1e-260``) never forces log-space, and automatically enters pure linear O(K^2) arithmetic on every
    step whose channel spread is <= 500 nats (e.g. step 1..L-1 after a -600 prior mixes), falling back to
    branchless -38-cutoff log-domain arithmetic only on individual extreme steps (F061).
    """
    samples, sites, n_classes = log_emissions.shape
    pairs = founders * (founders + 1) // 2
    output = np.full((samples, founders * founders), -np.inf)
    log_quality = np.empty_like(quality)
    for iv in range(len(quality)):
        for c in range(4):
            qv = quality[iv, c]
            log_quality[iv, c] = math.log(qv) if qv > 0.0 else -np.inf
    lp = math.log(error_fraction) if error_fraction > 0 else -np.inf
    ln = math.log1p(-error_fraction)
    # Precompute linear transition coeffs once across all samples.
    n_iv = len(lc0)
    tc0 = np.empty(n_iv, dtype=np.float64)
    tc1 = np.empty(n_iv, dtype=np.float64)
    tc2 = np.empty(n_iv, dtype=np.float64)
    for iv in range(n_iv):
        tc0[iv] = math.exp(lc0[iv]) if lc0[iv] > -np.inf else 0.0
        tc1[iv] = math.exp(lc1[iv]) if lc1[iv] > -np.inf else 0.0
        tc2[iv] = math.exp(lc2[iv]) if lc2[iv] > -np.inf else 0.0

    for sample in prange(samples):
        # Log-space upper-triangle buffers (length ``pairs``) and linear dual-scale buffers.
        normal = np.empty(pairs, dtype=np.float64)
        error = np.empty(pairs, dtype=np.float64)
        lin_n = np.empty(pairs, dtype=np.float64)
        lin_e = np.empty(pairs, dtype=np.float64)
        nxt_n = np.empty(pairs, dtype=np.float64)
        nxt_e = np.empty(pairs, dtype=np.float64)
        rn = np.empty(founders, dtype=np.float64)
        re = np.empty(founders, dtype=np.float64)
        em_lin = np.empty(n_classes, dtype=np.float64)
        first = sites - 1 if backward else 0
        k = 0
        for a in range(founders):
            for b in range(a, founders):
                prior = priors[sample, a * founders + b]
                n_v = prior + np.float64(log_emissions[sample, first, emission_indices[first, k]])
                e_v = prior
                if not backward:
                    n_v += ln
                    e_v += lp
                normal[k] = n_v
                error[k] = e_v
                k += 1

        in_lin = False
        scale_n = -np.inf
        scale_e = -np.inf
        e_active = False

        for step in range(1, sites):
            site = sites - 1 - step if backward else step
            interval = site if backward else site - 1
            nn_l, ne_l, en_l, ee_l = log_quality[interval, 0], log_quality[interval, 1], log_quality[interval, 2], log_quality[interval, 3]
            w0_l, w1_l, w2_l = lc0[interval], lc1[interval], lc2[interval]
            zero_cm = (w1_l == -np.inf) and (w2_l == -np.inf)

            # Fast 0 cM path (no founder mixing).
            if zero_cm:
                if in_lin:
                    for p in range(pairs):
                        normal[p] = (math.log(lin_n[p]) + scale_n) if lin_n[p] > 0.0 else -np.inf
                        error[p] = (math.log(lin_e[p]) + scale_e) if (e_active and lin_e[p] > 0.0) else -np.inf
                    in_lin = False
                for p in range(pairs):
                    hn = w0_l + normal[p]
                    he = w0_l + error[p]
                    if backward:
                        nv = _lse2_fast(nn_l + hn, ne_l + he)
                        ev = _lse2_fast(en_l + hn, ee_l + he)
                    else:
                        nv = _lse2_fast(nn_l + hn, en_l + he)
                        ev = _lse2_fast(ne_l + hn, ee_l + he)
                    normal[p] = nv + np.float64(log_emissions[sample, site, emission_indices[site, p]])
                    error[p] = ev
                continue

            # Try to enter dual-scale linear mode when current log spreads are <= 500 nats.
            if not in_lin:
                mx_n = -np.inf
                mn_n = np.inf
                mx_e = -np.inf
                mn_e = np.inf
                for p in range(pairs):
                    nv = normal[p]
                    ev = error[p]
                    if nv > mx_n:
                        mx_n = nv
                    if nv < mn_n:
                        mn_n = nv
                    if ev > mx_e:
                        mx_e = ev
                    if ev < mn_e:
                        mn_e = ev
                n_ok = math.isfinite(mx_n) and math.isfinite(mn_n) and (mx_n - mn_n <= 500.0)
                e_fin = math.isfinite(mx_e)
                e_ok = (mx_e == -np.inf) or (e_fin and math.isfinite(mn_e) and (mx_e - mn_e <= 500.0))
                if n_ok and e_ok:
                    scale_n = mx_n
                    for p in range(pairs):
                        lin_n[p] = math.exp(normal[p] - scale_n)
                    e_active = e_fin
                    if e_active:
                        scale_e = mx_e
                        for p in range(pairs):
                            lin_e[p] = math.exp(error[p] - scale_e)
                    else:
                        scale_e = -np.inf
                        for p in range(pairs):
                            lin_e[p] = 0.0
                    in_lin = True

            # Execute step in dual-scale linear mode if emissions are finite and output stays above 1e-220 * max.
            if in_lin:
                em_max = -np.inf
                em_min = np.inf
                for c in range(n_classes):
                    ev_c = np.float64(log_emissions[sample, site, c])
                    if ev_c > em_max:
                        em_max = ev_c
                    if ev_c < em_min:
                        em_min = ev_c
                em_ok = math.isfinite(em_max) and math.isfinite(em_min) and (em_max - em_min <= 200.0)
                if em_ok:
                    for c in range(n_classes):
                        em_lin[c] = math.exp(np.float64(log_emissions[sample, site, c]) - em_max)
                    w0, w1, w2 = tc0[interval], tc1[interval], tc2[interval]
                    for a in range(founders):
                        rn[a] = 0.0
                        re[a] = 0.0
                    k = 0
                    for a in range(founders):
                        rn[a] += lin_n[k]
                        if e_active:
                            re[a] += lin_e[k]
                        k += 1
                        for b in range(a + 1, founders):
                            vn = lin_n[k]
                            rn[a] += vn
                            rn[b] += vn
                            if e_active:
                                ve = lin_e[k]
                                re[a] += ve
                                re[b] += ve
                            k += 1
                    tot_n = 0.0
                    tot_e = 0.0
                    for a in range(founders):
                        tot_n += rn[a]
                        tot_e += re[a]
                    q_n_from_e = ne_l if backward else en_l
                    q_e_from_n = en_l if backward else ne_l
                    log_an = nn_l + scale_n
                    log_ae = (q_n_from_e + scale_e) if e_active else -np.inf
                    sn_out = log_an if log_an >= log_ae else log_ae
                    fac_nn = math.exp(log_an - sn_out) if (sn_out > -np.inf and log_an > sn_out - 700.0) else 0.0
                    fac_ne = math.exp(log_ae - sn_out) if (sn_out > -np.inf and log_ae > sn_out - 700.0) else 0.0
                    log_bn = q_e_from_n + scale_n
                    log_be = (ee_l + scale_e) if e_active else -np.inf
                    se_out = log_bn if log_bn >= log_be else log_be
                    fac_en = math.exp(log_bn - se_out) if (se_out > -np.inf and log_bn > se_out - 700.0) else 0.0
                    fac_ee = math.exp(log_be - se_out) if (se_out > -np.inf and log_be > se_out - 700.0) else 0.0

                    mx_n = 0.0
                    mn_n = np.inf
                    mx_e = 0.0
                    mn_e = np.inf
                    k = 0
                    for a in range(founders):
                        rna = rn[a]
                        rea = re[a]
                        for b in range(a, founders):
                            hn = w0 * lin_n[k] + w1 * (rna + rn[b]) + w2 * tot_n
                            he = (w0 * lin_e[k] + w1 * (rea + re[b]) + w2 * tot_e) if e_active else 0.0
                            nv = (fac_nn * hn + fac_ne * he) * em_lin[emission_indices[site, k]]
                            ev = fac_en * hn + fac_ee * he
                            nxt_n[k] = nv
                            nxt_e[k] = ev
                            if nv > mx_n:
                                mx_n = nv
                            if nv < mn_n:
                                mn_n = nv
                            if ev > mx_e:
                                mx_e = ev
                            if ev < mn_e:
                                mn_e = ev
                            k += 1
                    n_step_ok = (mx_n > 0.0) and math.isfinite(mx_n) and (mn_n >= 1e-220 * mx_n)
                    e_step_ok = (se_out == -np.inf) or ((mx_e > 0.0) and math.isfinite(mx_e) and (mn_e >= 1e-220 * mx_e))
                    if n_step_ok and e_step_ok:
                        inv_n = 1.0 / mx_n
                        for p in range(pairs):
                            lin_n[p] = nxt_n[p] * inv_n
                        scale_n = sn_out + em_max + math.log(mx_n)
                        if se_out > -np.inf:
                            inv_e = 1.0 / mx_e
                            for p in range(pairs):
                                lin_e[p] = nxt_e[p] * inv_e
                            scale_e = se_out + math.log(mx_e)
                            e_active = True
                        else:
                            for p in range(pairs):
                                lin_e[p] = 0.0
                            scale_e = -np.inf
                            e_active = False
                        continue
                # Emissions extreme or linear output dropped below floor: convert back to log-space for this step.
                for p in range(pairs):
                    normal[p] = (math.log(lin_n[p]) + scale_n) if lin_n[p] > 0.0 else -np.inf
                    error[p] = (math.log(lin_e[p]) + scale_e) if (e_active and lin_e[p] > 0.0) else -np.inf
                in_lin = False

            # Exact log-space step (fast -38-cutoff 4-way LSE, O(K^2) with O(K) row maxima).
            for a in range(founders):
                rn[a] = -np.inf
                re[a] = -np.inf
            # First find per-row maxima for exact shifted linear row-sum (1 log per row instead of K^2 log1p).
            k = 0
            for a in range(founders):
                nv = normal[k]
                ev = error[k]
                if nv > rn[a]:
                    rn[a] = nv
                if ev > re[a]:
                    re[a] = ev
                k += 1
                for b in range(a + 1, founders):
                    nv = normal[k]
                    ev = error[k]
                    if nv > rn[a]:
                        rn[a] = nv
                    if nv > rn[b]:
                        rn[b] = nv
                    if ev > re[a]:
                        re[a] = ev
                    if ev > re[b]:
                        re[b] = ev
                    k += 1
            # Accumulate exp(val - row_max) per row in nxt_n[:founders] / nxt_e[:founders].
            for a in range(founders):
                nxt_n[a] = 0.0
                nxt_e[a] = 0.0
            k = 0
            for a in range(founders):
                rna = rn[a]
                rea = re[a]
                if rna > -np.inf:
                    d = normal[k] - rna
                    if d > -38.0:
                        nxt_n[a] += 1.0 if d == 0.0 else math.exp(d)
                if rea > -np.inf:
                    d = error[k] - rea
                    if d > -38.0:
                        nxt_e[a] += 1.0 if d == 0.0 else math.exp(d)
                k += 1
                for b in range(a + 1, founders):
                    nv = normal[k]
                    ev = error[k]
                    if rna > -np.inf:
                        d = nv - rna
                        if d > -38.0:
                            nxt_n[a] += 1.0 if d == 0.0 else math.exp(d)
                    if rn[b] > -np.inf:
                        d = nv - rn[b]
                        if d > -38.0:
                            nxt_n[b] += 1.0 if d == 0.0 else math.exp(d)
                    if rea > -np.inf:
                        d = ev - rea
                        if d > -38.0:
                            nxt_e[a] += 1.0 if d == 0.0 else math.exp(d)
                    if re[b] > -np.inf:
                        d = ev - re[b]
                        if d > -38.0:
                            nxt_e[b] += 1.0 if d == 0.0 else math.exp(d)
                    k += 1
            tn = -np.inf
            te = -np.inf
            for a in range(founders):
                if rn[a] > -np.inf and nxt_n[a] > 0.0:
                    rn[a] = rn[a] + math.log(nxt_n[a])
                    tn = _lse2_fast(tn, rn[a])
                else:
                    rn[a] = -np.inf
                if re[a] > -np.inf and nxt_e[a] > 0.0:
                    re[a] = re[a] + math.log(nxt_e[a])
                    te = _lse2_fast(te, re[a])
                else:
                    re[a] = -np.inf
            w2_tn = w2_l + tn
            w2_te = w2_l + te
            k = 0
            for a in range(founders):
                w1_rna = w1_l + rn[a]
                w1_rea = w1_l + re[a]
                for b in range(a, founders):
                    hn = _lse4_fast(w0_l + normal[k], w1_rna, w1_l + rn[b], w2_tn)
                    he = _lse4_fast(w0_l + error[k], w1_rea, w1_l + re[b], w2_te)
                    if backward:
                        nv = _lse2_fast(nn_l + hn, ne_l + he)
                        ev = _lse2_fast(en_l + hn, ee_l + he)
                    else:
                        nv = _lse2_fast(nn_l + hn, en_l + he)
                        ev = _lse2_fast(ne_l + hn, ee_l + he)
                    nxt_n[k] = nv + np.float64(log_emissions[sample, site, emission_indices[site, k]])
                    nxt_e[k] = ev
                    k += 1
            for p in range(pairs):
                normal[p] = nxt_n[p]
                error[p] = nxt_e[p]

        if in_lin:
            for p in range(pairs):
                normal[p] = (math.log(lin_n[p]) + scale_n) if lin_n[p] > 0.0 else -np.inf
                error[p] = (math.log(lin_e[p]) + scale_e) if (e_active and lin_e[p] > 0.0) else -np.inf
        k = 0
        for a in range(founders):
            for b in range(a, founders):
                value = (
                    _lse2(normal[k] + ln, error[k] + lp)
                    if backward
                    else _lse2(normal[k], error[k])
                )
                output[sample, a * founders + b] = output[sample, b * founders + a] = value
                k += 1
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
