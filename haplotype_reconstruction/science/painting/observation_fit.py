"""Joint calibration of genotype-redraw rates and the per-allele misread rate."""

from __future__ import annotations

from collections.abc import Callable, Iterator
import math
from dataclasses import dataclass

import numpy as np
from numba import prange
from scipy.optimize import brentq, minimize
from scipy.special import expit

from ...contracts.likelihoods import gather_likelihoods
from ...contracts.observations import gather_observed
from ...core.kernels import bounded_team, kernel
from ..shared.cohort import painting_leave_one_out
from .parameters import (
    MATERIAL_RATE_DIFFERENCE,
    MISREAD_STARTS,
    PROFILE_NLL_RISE,
    RATE_FLOOR,
    RATE_LIMIT,
    RATE_SCORE_TOLERANCE,
    SANDWICH_WINDOWS_BP,
)

@dataclass(frozen=True)
class Cells:
    """Observed calibration cells sorted by sample and within sample by contig and marker.

    Coefficient columns hold A(0), A'(0), A''(0)/2, and B, where
    A(d) = p . (K_d L) and B = q[-n] . L. Sample offsets avoid an
    index per cell; ``markers`` carries int32 evidence column indices (read by family
    phase switch refinement), ``positions`` carries int64 physical bp coordinates
    (aligned per contig to ``SANDWICH_WINDOWS_BP[-1]``) defining both physical sandwich
    block scales, and ``fine_blocks`` optionally carries pre-binned int32 fine physical
    block indices (``SANDWICH_WINDOWS_BP[0]`` scale, aligned per contig to
    ``SANDWICH_WINDOWS_BP[-1]``) for pooled multi-contig fits.
    """

    coefficients: np.ndarray
    offsets: np.ndarray
    markers: np.ndarray | None = None
    positions: np.ndarray | None = None
    fine_blocks: np.ndarray | None = None

    @property
    def samples(self) -> int:
        return len(self.offsets) - 1


@dataclass(frozen=True)
class StreamedCells:
    """Per-contig streamed calibration cells avoiding concurrent multi-contig materialization (A36-11).

    ``offsets`` int64[N+1]: pooled per-sample observed cell offsets across all contigs.
    ``load_coefficients(idx)`` -> (coefficients float64[M_c, 4], local_offsets int64[N+1]).
    ``load_blocks(idx)`` -> (coefficients float64[M_c, 4], local_offsets int64[N+1], fine_blocks int32[M_c], n_slots int).
    """

    offsets: np.ndarray
    n_contigs: int
    load_coefficients: Callable[[int], tuple[np.ndarray, np.ndarray]]
    load_blocks: Callable[[int], tuple[np.ndarray, np.ndarray, np.ndarray, int]]

    @property
    def samples(self) -> int:
        return len(self.offsets) - 1

    def iter_shards(self):
        for idx in range(self.n_contigs):
            yield self.load_coefficients(idx)

    def iter_block_shards(self):
        """Yield block shards as ``(coeffs, offsets, fine_blocks, n_slots)`` or with a trailing ``contig_token``.

        Consecutive shards carrying the same non-None ``contig_token`` must share ``n_slots`` and are summed into
        one contig-level influence array before appending; 4-tuples and ``None`` tokens denote standalone contigs.
        """
        for idx in range(self.n_contigs):
            yield self.load_blocks(idx)


# Target transient working-set cap per tile in collect_cells / iter_cell_chunks (dimension-only).
_COLLECT_CHUNK_BYTES = 256 << 20
# Per-cell transient scratch bytes: gl (24) + p (16) + q (16) + leave-one-out temp (16) + seen (1).
_COLLECT_SCRATCH_BYTES_PER_CELL = 73


@kernel(overloads="f64[3]*3, b[2], i64[1]*3, f64[2], i32[1], i64[1]", parallel=True, nogil=True, cache=True)
def _fit_coefficients(gl, own, other, observed, sites, site_positions, offsets, coefficients, markers, positions):
    write_markers = len(markers) > 0
    write_positions = len(positions) > 0
    for n in prange(len(own)):
        cell = offsets[n]
        for s in range(len(sites)):
            if not observed[n, s]:
                continue
            l0, l1, l2 = gl[n, s]
            denom = l0 + l1 + l2
            if denom > 0.0:
                l0, l1, l2 = l0 / denom, l1 / denom, l2 / denom
            else:
                l0, l1, l2 = 1 / 3, 1 / 3, 1 / 3
            p0, p2 = own[n, s]
            p1 = max(0.0, (1.0 - p0) - p2)
            q0, q2 = other[n, s]
            q1 = max(0.0, (1.0 - q0) - q2)
            contrast = l0 - 2 * l1 + l2
            coefficients[cell, 0] = p0 * l0 + p1 * l1 + p2 * l2
            coefficients[cell, 1] = 2 * p0 * (l1 - l0) + p1 * contrast + 2 * p2 * (l1 - l2)
            coefficients[cell, 2] = contrast * (p0 - p1 + p2)
            coefficients[cell, 3] = q0 * l0 + q1 * l1 + q2 * l2
            if write_markers:
                markers[cell] = sites[s]
            if write_positions:
                positions[cell] = site_positions[s]
            cell += 1


def _count_observed_slab(
    observed, sites: np.ndarray, row_start: int, row_stop: int, step_n: int, budget: int
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return per-sample observed counts for ``[row_start, row_stop)`` and cached ``seen`` if it fits in ``budget``."""
    n_slab = row_stop - row_start
    n_sites = len(sites)
    if n_slab == 0 or n_sites == 0:
        return np.zeros(n_slab, dtype=np.int64), None
    if n_slab * n_sites <= budget:
        seen = np.require(gather_observed(observed, sites, slice(row_start, row_stop)), dtype=np.bool_,
                          requirements=("C", "W"))
        return seen.sum(axis=1, dtype=np.int64), seen
    counts = np.zeros(n_slab, dtype=np.int64)
    count_n = max(1, min(step_n, n_slab, budget))
    count_sites = max(1, budget // count_n)
    for start in range(row_start, row_stop, count_n):
        stop = min(start + count_n, row_stop)
        rows = slice(start, stop)
        loc = slice(start - row_start, stop - row_start)
        for c0 in range(0, n_sites, count_sites):
            c1 = min(n_sites, c0 + count_sites)
            counts[loc] += np.count_nonzero(gather_observed(observed, sites[c0:c1], rows), axis=1)
    return counts, None


def _fill_cells_slab(
    likelihoods,
    observed,
    sites: np.ndarray,
    site_positions: np.ndarray,
    own,
    sums,
    n_total: int,
    row_start: int,
    row_stop: int,
    offsets_slab: np.ndarray,
    cached_seen: np.ndarray | None,
    step_n: int,
    site_step: int,
    coefficients: np.ndarray,
    markers: np.ndarray,
    cell_positions: np.ndarray,
) -> None:
    """Populate ``coefficients``, ``markers``, and ``cell_positions`` for ``[row_start, row_stop)`` in bounded tiles."""
    n_sites = len(sites)
    for start in range(row_start, row_stop, step_n):
        stop = min(start + step_n, row_stop)
        rows = slice(start, stop)
        cursor = np.array(offsets_slab[start - row_start : stop - row_start], dtype=np.int64, copy=True)
        for c0 in range(0, n_sites, site_step):
            c1 = min(n_sites, c0 + site_step)
            sites_chunk = sites[c0:c1]
            if cached_seen is not None:
                seen_chunk = np.require(
                    cached_seen[start - row_start : stop - row_start, c0:c1], dtype=np.bool_, requirements=("C", "W")
                )
            else:
                seen_chunk = np.require(
                    gather_observed(observed, sites_chunk, rows), dtype=np.bool_, requirements=("C", "W")
                )
            if not bool(np.any(seen_chunk)):
                continue
            gl = np.require(gather_likelihoods(likelihoods, sites_chunk, rows), dtype=np.float64,
                            requirements=("C", "W"))
            p = np.require(own[rows, c0:c1], dtype=np.float64, requirements=("C", "W"))
            q = np.require(painting_leave_one_out(p, sums[c0:c1], n_total), dtype=np.float64, requirements=("C", "W"))
            with bounded_team(stop - start):
                _fit_coefficients(
                    gl, p, q, seen_chunk, sites_chunk, site_positions[c0:c1], cursor,
                    coefficients, markers, cell_positions,
                )
            cursor += np.count_nonzero(seen_chunk, axis=1)


def iter_cell_chunks(
    likelihoods,
    observed,
    sites,
    own,
    sums,
    batch_samples,
    *,
    positions=None,
    include_markers: bool = True,
    chunk_bytes: int | None = None,
) -> Iterator[tuple[int, int, Cells]]:
    """Yield ``(row_start, row_stop, Cells)`` over disjoint contiguous sample slabs bounded by ``chunk_bytes``.

    When one sample's output row fits within ``chunk_bytes // 2``, both the yielded slab buffers and transient
    ``gl``/``p``/``q``/``seen`` scratch stay within ``chunk_bytes`` (default ``_COLLECT_CHUNK_BYTES = 256 MiB``).
    """
    n_samples = len(own)
    sites_arr = np.require(sites, dtype=np.int64, requirements=("C", "W"))
    n_sites = len(sites_arr)
    if n_samples == 0:
        return
    budget = max(1, int(_COLLECT_CHUNK_BYTES if chunk_bytes is None else chunk_bytes))
    scratch_budget = max(1, budget // 2)
    out_budget = max(1, budget - scratch_budget)
    bytes_per_cell = 32 + (4 if include_markers else 0) + (8 if positions is not None else 0)
    slab_samples = max(1, min(n_samples, out_budget // max(1, bytes_per_cell * n_sites)))
    site_positions = (
        sites_arr if positions is None else np.require(positions, dtype=np.int64, requirements=("C", "W"))
    )
    req_batch = max(1, int(batch_samples))
    empty_markers = np.empty(0, dtype=np.int32)
    empty_positions = np.empty(0, dtype=np.int64)
    for r0 in range(0, n_samples, slab_samples):
        r1 = min(n_samples, r0 + slab_samples)
        n_slab = r1 - r0
        step_n = max(1, min(req_batch, n_slab, max(1, scratch_budget // _COLLECT_SCRATCH_BYTES_PER_CELL)))
        site_step = max(1, scratch_budget // max(1, step_n * _COLLECT_SCRATCH_BYTES_PER_CELL))
        counts, cached_seen = _count_observed_slab(observed, sites_arr, r0, r1, step_n, scratch_budget)
        local_offsets = np.r_[0, counts.cumsum()]
        total = int(local_offsets[-1])
        coefficients = np.empty((total, 4), dtype=np.float64)
        markers = np.empty(total, dtype=np.int32) if include_markers else empty_markers
        cell_positions = np.empty(total, dtype=np.int64) if positions is not None else empty_positions
        if total:
            _fill_cells_slab(
                likelihoods, observed, sites_arr, site_positions, own, sums, n_samples,
                r0, r1, local_offsets, cached_seen, step_n, site_step, coefficients, markers, cell_positions,
            )
        del cached_seen
        yield r0, r1, Cells(
            coefficients,
            local_offsets,
            markers if include_markers else None,
            None if positions is None else cell_positions,
        )


def collect_cells(
    likelihoods,
    observed,
    sites,
    own,
    sums,
    batch_samples,
    *,
    positions=None,
    include_markers: bool = True,
    chunk_bytes: int | None = None,
):
    """Use the held-out reference predictions and raw observed GLs to build one contig's cells.

    ``positions`` int64[H] (optional): physical bp position of each column in ``sites`` for
    physical ``SANDWICH_WINDOWS_BP`` block-sandwich SEs. Omitted output buffers (``positions=None`` or
    ``include_markers=False``) are not allocated, and transient ``seen``/``gl``/``p``/``q`` scratch is tiled
    within ``chunk_bytes`` (default ``_COLLECT_CHUNK_BYTES = 256 MiB``).
    """
    n_samples = len(own)
    sites_arr = np.require(sites, dtype=np.int64, requirements=("C", "W"))
    n_sites = len(sites_arr)
    if n_samples == 0 or n_sites == 0:
        return Cells(
            np.empty((0, 4), dtype=np.float64),
            np.zeros(n_samples + 1, dtype=np.int64),
            np.empty(0, dtype=np.int32) if include_markers else None,
            None if positions is None else np.empty(0, dtype=np.int64),
        )
    budget = max(1, int(_COLLECT_CHUNK_BYTES if chunk_bytes is None else chunk_bytes))
    step_n = max(1, min(int(batch_samples), n_samples, max(1, budget // _COLLECT_SCRATCH_BYTES_PER_CELL)))
    site_step = max(1, budget // max(1, step_n * _COLLECT_SCRATCH_BYTES_PER_CELL))
    site_positions = (
        sites_arr if positions is None else np.require(positions, dtype=np.int64, requirements=("C", "W"))
    )
    counts, cached_seen = _count_observed_slab(observed, sites_arr, 0, n_samples, step_n, budget)
    offsets = np.r_[0, counts.cumsum()]
    total = int(offsets[-1])
    coefficients = np.empty((total, 4), dtype=np.float64)
    markers = np.empty(total, dtype=np.int32) if include_markers else np.empty(0, dtype=np.int32)
    cell_positions = np.empty(total, dtype=np.int64) if positions is not None else np.empty(0, dtype=np.int64)
    if total:
        _fill_cells_slab(
            likelihoods, observed, sites_arr, site_positions, own, sums, n_samples,
            0, n_samples, offsets, cached_seen, step_n, site_step, coefficients, markers, cell_positions,
        )
    del cached_seen
    return Cells(
        coefficients,
        offsets,
        markers if include_markers else None,
        None if positions is None else cell_positions,
    )


@kernel(overloads="f64[2], i64[1], f64[1], f64", parallel=True, nogil=True, cache=True)
def _sum_derivatives(coefficients, offsets, eps, d):
    """Negative log likelihood, gradient, and arrowhead Hessian, one row per sample."""
    result = np.empty((len(eps), 6), dtype=np.float64)
    for n in prange(len(eps)):
        e = eps[n]
        keep = 1.0 - e
        loss, ge, gd, hee, hed, hdd = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        for i in range(offsets[n], offsets[n + 1]):
            a0, a1, a2, background = coefficients[i]
            a = a0 + d * (a1 + d * a2)
            derivative = a1 + 2.0 * d * a2
            q = keep * a + e * background
            loss -= np.log(q)
            inv = 1.0 / q
            u = (background - a) * inv
            v = keep * derivative * inv
            ge -= u
            gd -= v
            hee += u * u
            hed += derivative * inv + u * v
            hdd += v * v - 2.0 * keep * a2 * inv
        result[n, 0], result[n, 1], result[n, 2] = loss, ge, gd
        result[n, 3], result[n, 4], result[n, 5] = hee, hed, hdd
    return result


@kernel(overloads="f64[2], i64[1], f64[1]*2", parallel=True, nogil=True, cache=True)
def _relative_loss(coefficients, offsets, before, after):
    """Direct NLL change, resolving small improvements on a large coefficient tape."""
    change = np.empty(len(offsets) - 1)
    old_d, new_d = before[-1], after[-1]
    for n in prange(len(change)):
        old_e, new_e = before[n], after[n]
        total = 0.0
        for i in range(offsets[n], offsets[n + 1]):
            a0, a1, a2, background = coefficients[i]
            a = a0 + old_d * (a1 + old_d * a2)
            base = (1.0 - old_e) * a + old_e * background
            delta_a = (new_d - old_d) * (a1 + (new_d + old_d) * a2)
            delta = ((1.0 - new_e) * delta_a + (new_e - old_e) * (background - a)) / base
            if delta < -0.5:
                candidate = a0 + new_d * (a1 + new_d * a2)
                q = (1.0 - new_e) * candidate + new_e * background
                total += np.log(base) - np.log(q)
            else:
                total -= np.log1p(delta)
        change[n] = total
    return change


def _loss_change(cells, before, after):
    if isinstance(cells, StreamedCells):
        change = np.zeros(cells.samples, dtype=np.float64)
        before_c = np.ascontiguousarray(before, dtype=np.float64)
        after_c = np.ascontiguousarray(after, dtype=np.float64)
        with bounded_team(cells.samples):
            for coeffs, local_offsets in cells.iter_shards():
                change += _relative_loss(
                    np.ascontiguousarray(coeffs, dtype=np.float64),
                    np.ascontiguousarray(local_offsets, dtype=np.int64),
                    before_c,
                    after_c,
                )
        return float(change.sum())
    with bounded_team(cells.samples):
        change = _relative_loss(cells.coefficients, cells.offsets, before, after)
    return float(change.sum())


def derivatives(cells: Cells | StreamedCells, theta: np.ndarray):
    """Return NLL, gradient and the three arrowhead Hessian terms."""
    if isinstance(cells, StreamedCells):
        rows = np.zeros((cells.samples, 6), dtype=np.float64)
        eps_c = np.ascontiguousarray(theta[:-1], dtype=np.float64)
        d_val = float(theta[-1])
        with bounded_team(cells.samples):
            for coeffs, local_offsets in cells.iter_shards():
                rows += _sum_derivatives(
                    np.ascontiguousarray(coeffs, dtype=np.float64),
                    np.ascontiguousarray(local_offsets, dtype=np.int64),
                    eps_c,
                    d_val,
                )
        gradient = np.concatenate((rows[:, 1], [rows[:, 2].sum()]))
        return float(rows[:, 0].sum()), gradient, (rows[:, 3], rows[:, 4], float(rows[:, 5].sum()))
    with bounded_team(cells.samples):
        rows = _sum_derivatives(cells.coefficients, cells.offsets, np.ascontiguousarray(theta[:-1]), theta[-1])
    gradient = np.concatenate((rows[:, 1], [rows[:, 2].sum()]))
    return float(rows[:, 0].sum()), gradient, (rows[:, 3], rows[:, 4], float(rows[:, 5].sum()))


def solve_arrowhead(diagonal, cross, last, rhs, free):
    """Solve the free subspace by eliminating the independent sample directions."""
    result = np.zeros_like(rhs)
    keep = free[:-1]
    sample = rhs[:-1][keep] / diagonal[keep]
    if free[-1]:
        adjust = cross[keep] / diagonal[keep]
        schur = last - np.dot(cross[keep], adjust)
        result[-1] = (rhs[-1] - np.dot(cross[keep], sample)) / schur
        sample -= adjust * result[-1]
    result[:-1][keep] = sample
    return result


def _logit_objective(x, cells):
    theta = np.clip(RATE_LIMIT * expit(x), RATE_FLOOR, RATE_LIMIT)
    value, gradient, _ = derivatives(cells, theta)
    return value, gradient * theta * (1.0 - theta / RATE_LIMIT)


def _at_bound(theta):
    return (theta <= RATE_FLOOR * 1.0001) | (theta >= RATE_LIMIT)


def _projected_gradient(theta, gradient):
    outward = ((theta <= RATE_FLOOR * 1.0001) & (gradient > 0)) | ((theta >= RATE_LIMIT) & (gradient < 0))
    return np.where(outward, 0.0, gradient)


def _rate_score(cells, theta, gradient):
    counts = np.diff(cells.offsets)
    scales = np.maximum(1, np.r_[counts, cells.offsets[-1]])
    return float(np.max(np.abs(_projected_gradient(theta, gradient)) / scales))


def _polish(cells, theta):
    theta = np.clip(theta, RATE_FLOOR, RATE_LIMIT)
    value, gradient, hessian = derivatives(cells, theta)
    for steps in range(100):
        diagonal, cross, last = hessian
        projected = _projected_gradient(theta, gradient)
        free = (projected != 0) | (gradient == 0)
        free[:-1] &= diagonal > 0
        if _rate_score(cells, theta, gradient) < 1e-10:
            break
        with np.errstate(divide="ignore", invalid="ignore"):
            update = solve_arrowhead(diagonal, cross, last, -gradient, free)
        if not np.isfinite(update).all() or np.dot(update, gradient) >= 0.0:
            update = np.zeros_like(theta)
            curvature = np.concatenate((diagonal, [abs(last)]))
            update[free] = -gradient[free] / np.maximum(curvature[free], 1e-300)
        step = 1.0
        accepted = False
        hit_bound = False
        moved = 0.0
        while step > 1e-12:
            trial = np.clip(theta + step * update, RATE_FLOOR, RATE_LIMIT)
            moved = float(np.max(np.abs(trial - theta)))
            if moved == 0.0:
                break
            hit_bound = bool(
                np.any((trial == RATE_FLOOR) & (theta > RATE_FLOOR))
                or np.any((trial == RATE_LIMIT) & (theta < RATE_LIMIT))
            )
            if moved < RATE_FLOOR and not hit_bound:
                break
            if _loss_change(cells, theta, trial) <= 0.0:
                theta = trial
                value, gradient, hessian = derivatives(cells, theta)
                accepted = True
                break
            step /= 2.0
        if not accepted or (moved < RATE_FLOOR and not hit_bound):
            break
    return theta, (value, gradient, hessian), steps + 1


def _fit_start(cells, d_start, observed):
    # Return the projected Newton result when fit would call it converged and the curvature checks pass.
    # Use the logit search for flat, singular or unconverged starts.
    initial = np.full(cells.samples, MISREAD_STARTS[0])
    conditional = _profile_rates(cells, initial, d_start)
    theta, evaluated, steps = _polish(cells, np.r_[conditional, d_start])
    value, gradient, (diagonal, cross, last) = evaluated
    free = observed & ~_at_bound(theta[:-1])
    if _rate_score(cells, theta, gradient) <= RATE_SCORE_TOLERANCE and np.all(diagonal[observed] > 0):
        schur = last - np.sum(cross[free]**2 / diagonal[free])
        d = theta[-1]
        strict_bound = _at_bound(d) and gradient[-1] != 0 and _projected_gradient(d, gradient[-1]) == 0
        if strict_bound or (last > 0 and schur > 1e-10 * last):
            theta[:-1][~observed] = RATE_FLOOR
            return theta, dict(
                d_initial=d_start, loss=value, lbfgs_iterations=0, evaluations=0,
                lbfgs_message="Projected Newton converged", newton_steps=steps,
            )

    theta = np.empty(cells.samples + 1, dtype=np.float64)
    theta[:-1] = np.clip(conditional, 1e-8, 0.49)
    theta[-1] = min(0.49, max(1e-8, float(d_start)))
    start = np.log(theta / (RATE_LIMIT - theta))
    logit_low = math.log(RATE_FLOOR / (RATE_LIMIT - RATE_FLOOR))
    bounds = [(logit_low, 36.0)] * len(start)
    optimized = minimize(
        _logit_objective, start, args=(cells,), method="L-BFGS-B", jac=True, bounds=bounds,
        options=dict(maxiter=5000, maxfun=10000, ftol=1e-15, gtol=1e-9, maxcor=30),
    )
    theta, (value, _, _), steps = _polish(cells, RATE_LIMIT * expit(optimized.x))
    theta[:-1][~observed] = RATE_FLOOR
    return theta, dict(
        d_initial=d_start, loss=value,
        lbfgs_iterations=int(optimized.nit), evaluations=int(optimized.nfev),
        lbfgs_message=str(optimized.message), newton_steps=steps,
    )


@kernel(overloads="f64[2], i64[1], f64*2", parallel=True, nogil=True, cache=True)
def _epsilon_derivatives(coefficients, offsets, d, eps):
    """Common-rate score and the two information terms needed for its interval."""
    rows = np.empty((len(offsets) - 1, 3), dtype=np.float64)
    for n in prange(len(rows)):
        score, diagonal, cross = 0.0, 0.0, 0.0
        keep = 1.0 - eps
        for i in range(offsets[n], offsets[n + 1]):
            a0, a1, a2, background = coefficients[i]
            a = a0 + d * (a1 + d * a2)
            inv = 1.0 / (keep * a + eps * background)
            derivative = a1 + 2.0 * d * a2
            u = (background - a) * inv
            v = keep * derivative * inv
            score -= u
            diagonal += u * u
            cross += derivative * inv + u * v
        rows[n, 0], rows[n, 1], rows[n, 2] = score, diagonal, cross
    return rows


def _common_information(cells, d, eps):
    if isinstance(cells, StreamedCells):
        rows = np.zeros((cells.samples, 3), dtype=np.float64)
        d_val, e_val = float(d), float(eps)
        with bounded_team(cells.samples):
            for coeffs, local_offsets in cells.iter_shards():
                rows += _epsilon_derivatives(
                    np.ascontiguousarray(coeffs, dtype=np.float64),
                    np.ascontiguousarray(local_offsets, dtype=np.int64),
                    d_val,
                    e_val,
                )
        return tuple(float(column.sum()) for column in rows.T)
    with bounded_team(cells.samples):
        rows = _epsilon_derivatives(cells.coefficients, cells.offsets, d, eps)
    return tuple(float(column.sum()) for column in rows.T)


def common_epsilon(cells, d):
    """Maximize the concave common-rate likelihood conditional on fitted d."""
    def slope(eps):
        return _common_information(cells, d, eps)[0]

    if slope(RATE_FLOOR) >= 0.0:
        return RATE_FLOOR
    if slope(RATE_LIMIT) <= 0.0:
        return RATE_LIMIT
    return float(brentq(slope, RATE_FLOOR, RATE_LIMIT, xtol=RATE_FLOOR))


_MARKER_FINE_WIDTH = 50


def symmetric_fine_blocks(
    positions: np.ndarray,
    pos_min: int,
    pos_max: int,
    fine_width: int = SANDWICH_WINDOWS_BP[0],
    coarse_width: int = SANDWICH_WINDOWS_BP[-1],
) -> tuple[np.ndarray, int]:
    """Mirror-symmetric fine block indices in ``[0, n_fine)`` for coordinates in ``[pos_min, pos_max]``.

    Centers ``n_coarse = (pos_max - pos_min) // coarse_width + 1`` coarse blocks (``n_fine = n_coarse * ratio`` fine
    blocks) symmetrically on ``[pos_min, pos_max]`` so mirroring ``x -> pos_min + pos_max - x`` maps every non-midpoint
    fine block ``b`` to ``(n_fine - 1) - b`` and every coarse block ``c`` to ``(n_coarse - 1) - c``.
    """
    span = int(pos_max) - int(pos_min)
    ratio = int(coarse_width) // int(fine_width)
    n_coarse = span // int(coarse_width) + 1
    n_slots = n_coarse * ratio
    n_fine = (span // int(fine_width) + 1) if n_coarse == 1 else n_slots
    if len(positions) == 0:
        return np.empty(0, dtype=np.int64), n_slots
    pad = n_fine * int(fine_width) - span
    two_fine = 2 * int(fine_width)
    u = np.asarray(positions, dtype=np.int64) - int(pos_min)
    left = (2 * u + pad) // two_fine
    right = (n_fine - 1) - ((2 * (span - u) + pad) // two_fine)
    return np.where(2 * u <= span, left, right), n_slots


@kernel(
    overloads="f64[2], i64[1], i64[1]|i32[1], f64[1], f64*2, f64[1], f64*3, i64*4",
    parallel=True,
    nogil=True,
    cache=True,
)
def _block_influences(coefficients, offsets, positions, eps, d, common, d_sample, d_global,
                      common_curvature, common_cross, origin, width, blocks, span):
    """Return each library's contribution to each shared physical genomic block's influence."""
    result = np.zeros((len(eps), blocks, 2), dtype=np.float64)
    seen = np.zeros((len(eps), blocks), dtype=np.bool_)
    pad = blocks * width - span
    two_w = 2 * width
    for n in prange(len(eps)):
        eps_n = eps[n]
        first, stop = offsets[n], offsets[n + 1]
        block = -1
        su, sv, sc = 0.0, 0.0, 0.0
        for i in range(first, stop):
            pos_i = np.int64(positions[i])
            if width == 1:
                block_i = pos_i - origin
            else:
                u = pos_i - origin
                if 2 * u <= span:
                    block_i = (2 * u + pad) // two_w
                else:
                    block_i = (blocks - 1) - ((2 * (span - u) + pad) // two_w)
            if block_i != block and i != first:
                if 0 <= block < blocks:
                    influence_d = d_sample[n] * su + d_global * sv
                    influence_e = (sc - common_cross * influence_d) / common_curvature
                    result[n, block, 0] += influence_d
                    result[n, block, 1] += influence_e
                    seen[n, block] = True
                su, sv, sc = 0.0, 0.0, 0.0
            block = block_i
            a0, a1, a2, background = coefficients[i]
            a = a0 + d * (a1 + d * a2)
            inv = 1.0 / ((1.0 - eps_n) * a + eps_n * background)
            su += (background - a) * inv
            sv += (1.0 - eps_n) * (a1 + 2.0 * d * a2) * inv
            sc += (background - a) / ((1.0 - common) * a + common * background)
        if first < stop and 0 <= block < blocks:
            influence_d = d_sample[n] * su + d_global * sv
            influence_e = (sc - common_cross * influence_d) / common_curvature
            result[n, block, 0] += influence_d
            result[n, block, 1] += influence_e
            seen[n, block] = True
    return result, seen


def _interval(rate, se):
    return max(0.0, rate - 1.96 * se), min(RATE_LIMIT, rate + 1.96 * se)


def sampling_uncertainty(cells, theta, common, observed, *, hessian=None):
    """Physical-bp block sandwich conditional on the reference paintings and the active bounds.

    The common-score influence also follows the joint estimate of d. The
    observed-information correlation uses the prototype's joint sample mean.
    These quantities measure sampling variation conditional on the model fit.
    """
    d = theta[-1]
    diagonal, cross, last = derivatives(cells, theta)[2] if hessian is None else hessian
    identified = np.concatenate((observed & (diagonal > 0), [True]))
    unit_d = np.zeros_like(theta)
    unit_d[-1] = 1.0
    mean = np.concatenate((observed / max(1, observed.sum()), [0.0]))
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse_d = solve_arrowhead(diagonal, cross, last, unit_d, identified)
        inverse_mean = solve_arrowhead(diagonal, cross, last, mean, identified)
    var_mean = np.dot(mean, inverse_mean)
    var_d = inverse_d[-1]
    correlation = None
    if np.isfinite(var_mean) and np.isfinite(var_d) and var_mean > 0 and var_d > 0:
        correlation = float(np.dot(mean, inverse_d) / np.sqrt(var_mean * var_d))
    active = identified & ~_at_bound(theta)
    with np.errstate(divide="ignore", invalid="ignore"):
        d_influence = solve_arrowhead(diagonal, cross, last, unit_d, active)
    if not np.isfinite(d_influence).all() or d_influence[-1] < 0.0:
        return correlation, {}
    _, information, common_cross = _common_information(cells, d, common)
    if _at_bound(common) or information <= 0.0:
        information = np.inf
    windows = {}
    # The two physical scales share an origin and the coarse width is a multiple of the
    # fine width. Each block's influence is linear in its three score sums.
    fine_width = SANDWICH_WINDOWS_BP[0]
    coarse_width = SANDWICH_WINDOWS_BP[-1]
    ratio = coarse_width // fine_width
    if isinstance(cells, StreamedCells):
        fine_parts = []
        occ_parts = []
        cur_token = None
        fine_contig = None
        occ_contig = None
        eps_c = np.require(theta[:-1], dtype=np.float64, requirements=("C", "W"))
        d_inf_c = np.require(d_influence[:-1], dtype=np.float64, requirements=("C", "W"))
        d_glob = float(d_influence[-1])
        for shard in cells.iter_block_shards():
            if len(shard) == 5:
                coeffs_c, offsets_c, fb_c, n_slots_c, token = shard
            else:
                coeffs_c, offsets_c, fb_c, n_slots_c = shard
                token = None
            n_slots_i = int(n_slots_c)
            offsets_arr = np.asarray(offsets_c, dtype=np.int64)
            lo_val = int(offsets_arr[0])
            hi_val = int(offsets_arr[-1])
            if n_slots_i <= 0 or hi_val <= lo_val:
                continue
            if token is None or token != cur_token:
                if fine_contig is not None:
                    assert occ_contig is not None
                    fine_parts.append(fine_contig)
                    occ_parts.append(occ_contig)
                    fine_contig = None
                    occ_contig = None
                cur_token = token
            elif fine_contig is not None and len(fine_contig) != n_slots_i:
                raise ValueError(
                    f"block shard slot count {n_slots_i} disagrees with active contig {len(fine_contig)}"
                )
            # Restrict _block_influences to the shard's active sample span (and tile rows for huge n_slots)
            # so sample-slab streaming keeps transient RAM O(shard_bytes + n_slots) rather than O(N * n_slots).
            r_lo = int(np.searchsorted(offsets_arr, lo_val, side="right")) - 1
            r_hi = int(np.searchsorted(offsets_arr, hi_val, side="left"))
            row_step = max(1, (64 << 20) // max(1, n_slots_i * 17))
            coeffs_w = np.require(coeffs_c, dtype=np.float64, requirements=("C", "W"))
            fb_w = np.require(fb_c, dtype=np.int32 if fb_c.dtype == np.int32 else np.int64, requirements=("C", "W"))
            for s_lo in range(r_lo, r_hi, row_step):
                s_hi = min(r_hi, s_lo + row_step)
                if int(offsets_arr[s_hi]) <= int(offsets_arr[s_lo]):
                    continue
                offsets_w = np.require(offsets_arr[s_lo : s_hi + 1], dtype=np.int64, requirements=("C", "W"))
                eps_w = np.require(eps_c[s_lo:s_hi], dtype=np.float64, requirements=("C", "W"))
                d_inf_w = np.require(d_inf_c[s_lo:s_hi], dtype=np.float64, requirements=("C", "W"))
                with bounded_team(s_hi - s_lo):
                    rows_c, seen_c = _block_influences(
                        coeffs_w, offsets_w, fb_w, eps_w, d, common,
                        d_inf_w, d_glob, information, common_cross, 0, 1, n_slots_i, 0,
                    )
                if fine_contig is None:
                    fine_contig = rows_c.sum(axis=0)
                    occ_contig = seen_c.any(axis=0)
                else:
                    assert occ_contig is not None
                    fine_contig += rows_c.sum(axis=0)
                    occ_contig |= seen_c.any(axis=0)
                del rows_c, seen_c
            del coeffs_c, coeffs_w, fb_c, fb_w
        if fine_contig is not None:
            assert occ_contig is not None
            fine_parts.append(fine_contig)
            occ_parts.append(occ_contig)
        if not fine_parts:
            return correlation, {}
        fine = np.concatenate(fine_parts, axis=0)
        occupied = np.concatenate(occ_parts, axis=0)
        blocks = len(fine)
    else:
        if cells.fine_blocks is not None:
            raw_fb = np.asarray(cells.fine_blocks)
            coords = np.require(
                raw_fb,
                dtype=np.int32 if raw_fb.dtype == np.int32 else np.int64,
                requirements=("C", "W"),
            )
            step_width = 1
            coarse_step = ratio
        elif cells.positions is not None:
            coords = np.require(cells.positions, dtype=np.int64, requirements=("C", "W"))
            step_width = fine_width
            coarse_step = coarse_width
        elif cells.markers is not None:
            coords = np.require(cells.markers, dtype=np.int64, requirements=("C", "W"))
            step_width = _MARKER_FINE_WIDTH
            coarse_step = _MARKER_FINE_WIDTH * ratio
        else:
            raise ValueError("Cells requires fine_blocks, positions, or markers for block sandwich")
        nonempty = np.diff(cells.offsets) > 0
        start_all = int(cells.offsets[0])
        stop_all = int(cells.offsets[-1])
        if not nonempty.any() or stop_all <= start_all or len(coords) == 0:
            return correlation, {}
        active_coords = coords[start_all:stop_all]
        if cells.fine_blocks is not None:
            origin = (int(active_coords.min()) // ratio) * ratio
            blocks = int(active_coords.max()) - origin + 1
            span = 0
        else:
            origin = int(active_coords.min())
            span = int(active_coords.max()) - origin
            n_coarse = span // coarse_step + 1
            blocks = (span // step_width + 1) if n_coarse == 1 else n_coarse * ratio
        coeffs = np.require(cells.coefficients, dtype=np.float64, requirements=("C", "W"))
        offsets = np.require(cells.offsets, dtype=np.int64, requirements=("C", "W"))
        with bounded_team(cells.samples):
            rows, seen = _block_influences(
                coeffs, offsets, coords, np.require(theta[:-1], dtype=np.float64, requirements=("C", "W")), d, common,
                np.require(d_influence[:-1], dtype=np.float64, requirements=("C", "W")), d_influence[-1],
                information, common_cross, origin, step_width, blocks, span,
            )
        fine = rows.sum(axis=0)
        occupied = seen.any(axis=0)
    for width in SANDWICH_WINDOWS_BP:
        starts = np.arange(0, blocks, width // SANDWICH_WINDOWS_BP[0])
        influences = np.add.reduceat(fine, starts, axis=0).T
        d_se, eps_se = (float(np.linalg.norm(r)) for r in influences)
        windows[str(width)] = dict(
            d_se=None if _at_bound(d) else d_se,
            d_interval=None if _at_bound(d) else _interval(d, d_se),
            epsilon_se=None if np.isinf(information) else eps_se,
            epsilon_interval=None if np.isinf(information) else _interval(common, eps_se),
            correlation=float(np.dot(*influences) / (d_se * eps_se)) if d_se and eps_se else None,
            blocks=int(np.count_nonzero(np.logical_or.reduceat(occupied, starts))),
        )
    return correlation, windows


@kernel(overloads="f64[2], i64[1], f64[1], f64", parallel=True, nogil=True, cache=True)
def _profile_sample_rates(coefficients, offsets, initial, d):
    """At fixed d, solve each concave sample likelihood with bracketed Newton."""
    rates = initial.copy()
    for n in prange(len(rates)):
        lo, hi = RATE_FLOOR, RATE_LIMIT
        eps = rates[n]
        for _ in range(60):
            score, curvature = 0.0, 0.0
            for i in range(offsets[n], offsets[n + 1]):
                a0, a1, a2, background = coefficients[i]
                a = a0 + d * (a1 + d * a2)
                u = (background - a) / ((1.0 - eps) * a + eps * background)
                score += u
                curvature += u * u
            if score == 0.0:
                break
            if score > 0.0:
                lo = eps
            else:
                hi = eps
            trial = min(RATE_LIMIT, max(RATE_FLOOR, eps + score / curvature))
            if abs(trial - eps) <= RATE_FLOOR:
                eps = trial
                break
            eps = trial if lo < trial < hi else (lo + hi) / 2.0
        rates[n] = eps
    return rates


@kernel(overloads="f64[2], i64[1], f64[1], b[1], f64", parallel=True, nogil=True, cache=True)
def _profile_sample_step(coefficients, offsets, rates, active, d):
    """One streamed Newton score/curvature evaluation over active samples only."""
    n_samples = len(rates)
    score = np.zeros(n_samples, dtype=np.float64)
    curvature = np.zeros(n_samples, dtype=np.float64)
    for n in prange(n_samples):
        if not active[n]:
            continue
        eps = rates[n]
        sc, cv = 0.0, 0.0
        for i in range(offsets[n], offsets[n + 1]):
            a0, a1, a2, background = coefficients[i]
            a = a0 + d * (a1 + d * a2)
            u = (background - a) / ((1.0 - eps) * a + eps * background)
            sc += u
            cv += u * u
        score[n] = sc
        curvature[n] = cv
    return score, curvature


def _profile_rates(cells, initial, d):
    if not isinstance(cells, StreamedCells):
        with bounded_team(cells.samples):
            return _profile_sample_rates(cells.coefficients, cells.offsets, initial, d)
    rates = np.array(initial, dtype=np.float64, copy=True)
    n = len(rates)
    lo = np.full(n, RATE_FLOOR, dtype=np.float64)
    hi = np.full(n, RATE_LIMIT, dtype=np.float64)
    active = np.ones(n, dtype=np.bool_)
    d_val = float(d)
    for _ in range(60):
        if not active.any():
            break
        score = np.zeros(n, dtype=np.float64)
        curvature = np.zeros(n, dtype=np.float64)
        with bounded_team(n):
            for coeffs, local_offsets in cells.iter_shards():
                sc, cv = _profile_sample_step(
                    np.ascontiguousarray(coeffs, dtype=np.float64),
                    np.ascontiguousarray(local_offsets, dtype=np.int64),
                    rates,
                    active,
                    d_val,
                )
                score += sc
                curvature += cv
        for idx in np.flatnonzero(active):
            sc = float(score[idx])
            cv = float(curvature[idx])
            if sc == 0.0:
                active[idx] = False
                continue
            eps = float(rates[idx])
            if sc > 0.0:
                lo[idx] = eps
            else:
                hi[idx] = eps
            trial = min(RATE_LIMIT, max(RATE_FLOOR, eps + sc / cv))
            if abs(trial - eps) <= RATE_FLOOR:
                rates[idx] = trial
                active[idx] = False
                continue
            rates[idx] = trial if lo[idx] < trial < hi[idx] else (lo[idx] + hi[idx]) / 2.0
    return rates


def _profile_interval(rate, rise):
    """First one-sided crossing of the likelihood-ratio cutoff inside the rate domain."""
    lower = rate < RATE_LIMIT
    end = RATE_LIMIT if lower else RATE_FLOOR
    step = 1e-8 if lower else -1e-8
    inside = rate
    while True:
        outside = float(np.clip(rate + step, RATE_FLOOR, RATE_LIMIT))
        if rise(outside) >= PROFILE_NLL_RISE:
            bound = brentq(lambda r: rise(r) - PROFILE_NLL_RISE, min(inside, outside), max(inside, outside),
                           xtol=RATE_FLOOR)
            break
        if outside == end:
            bound = end if lower else 0.0
            break
        inside = outside
        step *= 2.0
    return (0.0, bound) if lower else (bound, RATE_LIMIT)


def _boundary_profiles(cells, theta, common):
    """Nominal one-sided limits under the independent-cell likelihood."""
    d = theta[-1]
    profiles = dict(d=None, epsilon=None)
    if _at_bound(d):
        def d_rise(trial):
            rates = _profile_rates(cells, theta[:-1], trial)
            return _loss_change(cells, theta, np.r_[rates, trial])

        profiles["d"] = _profile_interval(d, d_rise)
    if _at_bound(common):
        base = np.r_[np.full(cells.samples, common), d]

        def epsilon_rise(trial):
            return _loss_change(cells, base, np.r_[np.full(cells.samples, trial), d])

        profiles["epsilon"] = _profile_interval(common, epsilon_rise)
    return profiles


@kernel(overloads="f64[2], i64*2, f64*3", inline="always", nogil=True, cache=True)
def _sample_profile_rise(coefficients, start, stop, fitted, trial, d):
    loss, slope = 0.0, 0.0
    for i in range(start, stop):
        a0, a1, a2, background = coefficients[i]
        a = a0 + d * (a1 + d * a2)
        base = (1.0 - fitted) * a + fitted * background
        contrast = background - a
        delta = (trial - fitted) * contrast / base
        q = (1.0 - trial) * a + trial * background
        loss += np.log(base) - np.log(q) if delta < -0.5 else -np.log1p(delta)
        slope -= contrast / q if q > 0.0 else 0.0
    return loss, slope


@kernel(overloads="f64[2], i64[1], f64[1], f64", parallel=True, nogil=True, cache=True)
def _sample_profile_ranges(coefficients, offsets, rates, d):
    """Bracket the convex conditional NLL sublevel set, one row per library."""
    ranges = np.empty((len(rates), 2), dtype=np.float64)
    for n in prange(len(rates)):
        start, stop = offsets[n], offsets[n + 1]
        fitted = rates[n]
        for side in range(2):
            inside = fitted
            outside = 0.0 if side == 0 else RATE_LIMIT
            trial = outside
            for _ in range(60):
                rise, slope = _sample_profile_rise(coefficients, start, stop, fitted, trial, d)
                if rise <= PROFILE_NLL_RISE:
                    if trial == outside:
                        break
                    inside = trial
                else:
                    outside = trial
                    if rise - PROFILE_NLL_RISE <= 1e-8:
                        break
                if abs(outside - inside) <= RATE_FLOOR:
                    break
                next_trial = trial - (rise - PROFILE_NLL_RISE) / slope if slope != 0.0 else trial
                lo, hi = min(inside, outside), max(inside, outside)
                if not lo < next_trial < hi or abs(next_trial - trial) <= RATE_FLOOR:
                    next_trial = (inside + outside) / 2.0
                trial = next_trial
            # Keep the outer bracket endpoint so the supported set is covered.
            ranges[n, side] = outside
    return ranges


@kernel(overloads="f64[2], i64[1], f64[1], f64[2], b[2], f64", parallel=True, nogil=True, cache=True)
def _sample_profile_rise_batch(coefficients, offsets, fitted, trial, active, d):
    """One streamed lockstep rise/slope evaluation across all active (sample, side) pairs."""
    n_samples = len(fitted)
    rise = np.zeros((n_samples, 2), dtype=np.float64)
    slope = np.zeros((n_samples, 2), dtype=np.float64)
    for n in prange(n_samples):
        start, stop = offsets[n], offsets[n + 1]
        if start >= stop:
            continue
        for side in range(2):
            if active[n, side]:
                r, s = _sample_profile_rise(coefficients, start, stop, fitted[n], trial[n, side], d)
                rise[n, side] = r
                slope[n, side] = s
    return rise, slope


def sample_profile_ranges(cells: Cells | StreamedCells, rates: np.ndarray, d: float) -> tuple[tuple[float, float], ...]:
    """Library redraw ranges at fitted d and other rates, with 2 ΔNLL ≤ 2.70554."""
    if isinstance(cells, StreamedCells):
        rates_c = np.ascontiguousarray(rates, dtype=np.float64)
        n = len(rates_c)
        inside = np.repeat(rates_c[:, None], 2, axis=1)
        outside = np.empty((n, 2), dtype=np.float64)
        outside[:, 0] = 0.0
        outside[:, 1] = RATE_LIMIT
        trial = outside.copy()
        active = np.ones((n, 2), dtype=np.bool_)
        d_val = float(d)
        for _ in range(60):
            if not active.any():
                break
            rise_sum = np.zeros((n, 2), dtype=np.float64)
            slope_sum = np.zeros((n, 2), dtype=np.float64)
            with bounded_team(n):
                for coeffs, local_offsets in cells.iter_shards():
                    r_part, s_part = _sample_profile_rise_batch(
                        np.ascontiguousarray(coeffs, dtype=np.float64),
                        np.ascontiguousarray(local_offsets, dtype=np.int64),
                        rates_c,
                        trial,
                        active,
                        d_val,
                    )
                    rise_sum += r_part
                    slope_sum += s_part
            for idx in range(n):
                for side in range(2):
                    if not active[idx, side]:
                        continue
                    rise = float(rise_sum[idx, side])
                    slope = float(slope_sum[idx, side])
                    tr = float(trial[idx, side])
                    if rise <= PROFILE_NLL_RISE:
                        if tr == outside[idx, side]:
                            active[idx, side] = False
                            continue
                        inside[idx, side] = tr
                    else:
                        outside[idx, side] = tr
                        if rise - PROFILE_NLL_RISE <= 1e-8:
                            active[idx, side] = False
                            continue
                    ins, outs = float(inside[idx, side]), float(outside[idx, side])
                    if abs(outs - ins) <= RATE_FLOOR:
                        active[idx, side] = False
                        continue
                    next_trial = tr - (rise - PROFILE_NLL_RISE) / slope if slope != 0.0 else tr
                    lo, hi = min(ins, outs), max(ins, outs)
                    if not lo < next_trial < hi or abs(next_trial - tr) <= RATE_FLOOR:
                        next_trial = (ins + outs) / 2.0
                    trial[idx, side] = next_trial
        return tuple((float(lo), float(hi)) for lo, hi in outside)
    with bounded_team(cells.samples):
        ranges = _sample_profile_ranges(cells.coefficients, cells.offsets, rates, d)
    return tuple((float(lo), float(hi)) for lo, hi in ranges)


def fit(cells: Cells | StreamedCells, pilot_epsilon: float, *, start_fit=None) -> dict:
    """Fit the two rates. Retain the better likelihood for downstream working rates on unresolved data."""
    observed = np.diff(cells.offsets) > 0
    if not observed.any():
        return dict(
            epsilon=pilot_epsilon, sample_rates=None, allele_misread=0.0, allele_misread_se=None,
            eps_d_correlation=None, sandwich={}, starts=(), starts_agreement=None, observed_cells=0,
            unresolved=True, sample_rate_unresolved=tuple(True for _ in observed),
            sample_rate_profile=tuple((0.0, RATE_LIMIT) for _ in observed),
            allele_misread_at_bound=None, epsilon_at_bound=None, boundary_profile={},
        )
    solve = _fit_start if start_fit is None else start_fit
    fits = []
    for start in MISREAD_STARTS:
        theta, row = solve(cells, start, observed)
        value, gradient, hessian = derivatives(cells, theta)
        score = _rate_score(cells, theta, gradient)
        row.update(loss=value, projected_gradient_norm=float(np.linalg.norm(_projected_gradient(theta, gradient))),
                   projected_score_per_cell=score, rate_converged=score <= RATE_SCORE_TOLERANCE)
        fits.append((theta, row, gradient[-1], hessian))
    delta = _loss_change(cells, fits[0][0], fits[1][0])
    fits[1][1]["loss"] = fits[0][1]["loss"] + delta
    theta, best, d_gradient, (diagonal, cross, last) = fits[int(delta < 0)]
    sample_difference = np.abs(fits[0][0][:-1] - fits[1][0][:-1])
    agreement = dict(
        d=float(abs(fits[0][0][-1] - fits[1][0][-1])),
        epsilon_max=float(sample_difference.max()),
        nll=abs(delta),
    )
    indistinguishable = agreement["nll"] <= max(1e-6, 32 * np.spacing(abs(best["loss"])))
    informative = observed & (diagonal > 0)
    free = informative & ~_at_bound(theta[:-1])
    schur = last - np.sum(cross[free]**2 / diagonal[free])
    ridge = indistinguishable and agreement["d"] >= MATERIAL_RATE_DIFFERENCE
    d_at_bound = _at_bound(theta[-1])
    strict_bound = d_at_bound and _projected_gradient(theta[-1], d_gradient) == 0 and d_gradient != 0
    singular_d = not strict_bound and (last <= 0 or schur <= 1e-10 * abs(last))
    unresolved_d = ridge or singular_d or not best["rate_converged"]
    unresolved_samples = ~informative | unresolved_d
    unresolved_samples |= indistinguishable & (sample_difference >= MATERIAL_RATE_DIFFERENCE)
    unresolved = bool(np.any(unresolved_samples & observed) or unresolved_d)
    common = common_epsilon(cells, theta[-1])
    correlation, sandwich = (None, {}) if unresolved_d else sampling_uncertainty(
        cells, theta, common, observed, hessian=(diagonal, cross, last),
    )
    profiles = {} if unresolved_d else _boundary_profiles(cells, theta, common)
    return dict(
        epsilon=common, sample_rates=np.where(observed, theta[:-1], common),
        allele_misread=float(theta[-1]), allele_misread_se=sandwich.get(str(SANDWICH_WINDOWS_BP[-1]), {}).get("d_se"),
        eps_d_correlation=correlation, sandwich=sandwich, starts=tuple(row for _, row, _, _ in fits),
        starts_agreement=agreement, observed_cells=int(cells.offsets[-1]), unresolved=unresolved,
        sample_rate_unresolved=tuple(bool(v) for v in unresolved_samples),
        sample_rate_profile=sample_profile_ranges(cells, theta[:-1], theta[-1]),
        allele_misread_at_bound=bool(_at_bound(theta[-1])), epsilon_at_bound=bool(_at_bound(common)),
        boundary_profile=profiles,
    )
