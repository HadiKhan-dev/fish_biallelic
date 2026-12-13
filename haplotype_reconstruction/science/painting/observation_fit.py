"""Joint calibration of genotype-redraw rates and the per-allele misread rate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import prange, types
from scipy.optimize import brentq, minimize
from scipy.special import expit

from ...contracts.likelihoods import gather_likelihoods
from ...contracts.observations import gather_observed
from ...core.kernels import bounded_team, kernel
from ..shared.cohort import painting_leave_one_out

RATE_LIMIT = 0.5
"""Scale of the prototype's rate logits; the former robustness grid does not constrain the fit."""
RATE_FLOOR = 1e-12
"""Numerical lower limit of the joint fit; keeps positive density at boundary cells."""
MISREAD_STARTS = (0.001, 0.01)
"""Initial per-allele error probabilities for the two independent fits in the recovery study."""
SANDWICH_WINDOWS_BP = (50_000, 500_000)
"""Physical block widths (bp: 50 kb, 500 kb; Wave 0C H12) for the two block-sandwich SE scales."""
RATE_SCORE_TOLERANCE = 1e-7
"""Maximum projected rate score per observed cell for a converged fit."""
MATERIAL_RATE_DIFFERENCE = 1e-4
"""Absolute difference of 0.01 percentage points between the two fitted starts."""
PROFILE_NLL_RISE = 1.352771727
"""One-sided 95% likelihood-ratio cutoff, half the 90th percentile of chi-square with one degree of freedom."""

_F = types.float64
_I = types.int64
_F1 = types.Array(_F, 1, "C")
_F2 = types.Array(_F, 2, "C")
_I1 = types.Array(_I, 1, "C")
_MARKERS = types.Array(types.int32, 1, "C")
_GL = types.Array(_F, 3, "C")
_SEEN = types.Array(types.boolean, 2, "C")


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


@kernel(overloads=((_GL, _GL, _GL, _SEEN, _I1, _I1, _I1, _F2, _MARKERS, _I1),), parallel=True, nogil=True, cache=True)
def _fit_coefficients(gl, own, other, observed, sites, site_positions, offsets, coefficients, markers, positions):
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
            markers[cell] = sites[s]
            positions[cell] = site_positions[s]
            cell += 1


def collect_cells(likelihoods, observed, sites, own, sums, batch_samples, *, positions=None):
    """Use the held-out reference predictions and raw observed GLs to build one contig's cells.

    ``positions`` int64[H] (optional): physical bp position of each column in ``sites`` for
    physical ``SANDWICH_WINDOWS_BP`` block-sandwich SEs.
    """
    sites = np.require(sites, dtype=np.int64, requirements=("C", "W"))
    site_positions = (
        sites if positions is None else np.require(positions, dtype=np.int64, requirements=("C", "W"))
    )
    seen = np.require(gather_observed(observed, sites), dtype=np.bool_, requirements=("C", "W"))
    offsets = np.r_[0, seen.sum(axis=1, dtype=np.int64).cumsum()]
    coefficients = np.empty((offsets[-1], 4), dtype=np.float64)
    markers = np.empty(offsets[-1], dtype=np.int32)
    cell_positions = np.empty(offsets[-1], dtype=np.int64)
    for start in range(0, len(own), batch_samples):
        stop = min(start + batch_samples, len(own))
        rows = slice(start, stop)
        gl = np.require(gather_likelihoods(likelihoods, sites, rows), dtype=np.float64, requirements=("C", "W"))
        p = np.require(own[rows], dtype=np.float64, requirements=("C", "W"))
        q = painting_leave_one_out(p, sums, len(own))
        with bounded_team(stop - start):
            _fit_coefficients(
                gl, p, q, seen[rows], sites, site_positions, offsets[start:stop + 1],
                coefficients, markers, cell_positions,
            )
    return Cells(coefficients, offsets, markers, None if positions is None else cell_positions)


@kernel(overloads=((_F2, _I1, _F1, _F),), parallel=True, nogil=True, cache=True)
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


@kernel(overloads=((_F2, _I1, _F1, _F1),), parallel=True, nogil=True, cache=True)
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
    with bounded_team(cells.samples):
        change = _relative_loss(cells.coefficients, cells.offsets, before, after)
    return float(change.sum())


def derivatives(cells: Cells, theta: np.ndarray):
    """Return NLL, gradient and the three arrowhead Hessian terms."""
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
    theta = RATE_LIMIT * expit(x)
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
        while step > 1e-12:
            trial = np.clip(theta + step * update, RATE_FLOOR, RATE_LIMIT)
            moved = np.max(np.abs(trial - theta))
            if moved < RATE_FLOOR:
                break
            if _loss_change(cells, theta, trial) <= 0.0:
                theta = trial
                value, gradient, hessian = derivatives(cells, theta)
                break
            step /= 2.0
        else:
            break
        if moved < RATE_FLOOR:
            break
    return theta, (value, gradient, hessian), steps + 1


def _fit_start(cells, d_start, observed):
    # Return the projected Newton result when fit would call it converged and the curvature checks pass.
    # Use the logit search for flat, singular or unconverged starts.
    initial = np.full(cells.samples, MISREAD_STARTS[0])
    with bounded_team(cells.samples):
        conditional = _profile_sample_rates(cells.coefficients, cells.offsets, initial, d_start)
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

    theta = np.full(cells.samples + 1, MISREAD_STARTS[0])
    theta[-1] = d_start
    # Start each sample near its conditional optimum at the current d.
    for _ in range(30):
        _, gradient, (diagonal, _, _) = derivatives(cells, theta)
        theta[:-1] = np.clip(theta[:-1] - gradient[:-1] / np.maximum(diagonal, 1e-300), 1e-8, 0.49)
    start = np.log(theta / (RATE_LIMIT - theta))
    optimized = minimize(
        _logit_objective, start, args=(cells,), method="L-BFGS-B", jac=True,
        options=dict(maxiter=5000, maxfun=10000, ftol=1e-15, gtol=1e-9, maxcor=30),
    )
    theta, (value, _, _), steps = _polish(cells, RATE_LIMIT * expit(optimized.x))
    theta[:-1][~observed] = RATE_FLOOR
    return theta, dict(
        d_initial=d_start, loss=value,
        lbfgs_iterations=int(optimized.nit), evaluations=int(optimized.nfev),
        lbfgs_message=str(optimized.message), newton_steps=steps,
    )


@kernel(overloads=((_F2, _I1, _F, _F),), parallel=True, nogil=True, cache=True)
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


@kernel(
    overloads=(
        (_F2, _I1, _I1, _F1, _F, _F, _F1, _F, _F, _F, _I, _I, _I),
        (_F2, _I1, _MARKERS, _F1, _F, _F, _F1, _F, _F, _F, _I, _I, _I),
    ),
    parallel=True,
    nogil=True,
    cache=True,
)
def _block_influences(coefficients, offsets, positions, eps, d, common, d_sample, d_global,
                      common_curvature, common_cross, origin, width, blocks):
    """Return each library's contribution to each shared physical genomic block's influence."""
    result = np.zeros((len(eps), blocks, 2), dtype=np.float64)
    seen = np.zeros((len(eps), blocks), dtype=np.bool_)
    for n in prange(len(eps)):
        eps_n = eps[n]
        first, stop = offsets[n], offsets[n + 1]
        block = -1
        su, sv, sc = 0.0, 0.0, 0.0
        for i in range(first, stop):
            pos_i = np.int64(positions[i])
            block_i = pos_i - origin if width == 1 else (pos_i - origin) // width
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
    if cells.fine_blocks is not None:
        raw_fb = np.asarray(cells.fine_blocks)
        coords = np.require(
            raw_fb,
            dtype=np.int32 if raw_fb.dtype == np.int32 else np.int64,
            requirements=("C", "W"),
        )
        step_width = 1
    else:
        raw_coords = cells.markers if cells.positions is None else cells.positions
        if raw_coords is None:
            raise ValueError("Cells requires fine_blocks, positions, or markers for block sandwich")
        coords = np.require(raw_coords, dtype=np.int64, requirements=("C", "W"))
        step_width = fine_width
    nonempty = np.diff(cells.offsets) > 0
    start_all = int(cells.offsets[0])
    stop_all = int(cells.offsets[-1])
    if not nonempty.any() or stop_all <= start_all or len(coords) == 0:
        return correlation, {}
    active_coords = coords[start_all:stop_all]
    if cells.fine_blocks is not None:
        origin = (int(active_coords.min()) // ratio) * ratio
        blocks = int(active_coords.max()) - origin + 1
    else:
        origin = (int(active_coords.min()) // coarse_width) * coarse_width
        blocks = (int(active_coords.max()) - origin) // fine_width + 1
    coeffs = np.require(cells.coefficients, dtype=np.float64, requirements=("C", "W"))
    offsets = np.require(cells.offsets, dtype=np.int64, requirements=("C", "W"))
    with bounded_team(cells.samples):
        rows, seen = _block_influences(
            coeffs, offsets, coords, np.require(theta[:-1], dtype=np.float64, requirements=("C", "W")), d, common,
            np.require(d_influence[:-1], dtype=np.float64, requirements=("C", "W")), d_influence[-1],
            information, common_cross, origin, step_width, blocks,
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


@kernel(overloads=((_F2, _I1, _F1, _F),), parallel=True, nogil=True, cache=True)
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
            with bounded_team(cells.samples):
                rates = _profile_sample_rates(cells.coefficients, cells.offsets, theta[:-1], trial)
            return _loss_change(cells, theta, np.r_[rates, trial])

        profiles["d"] = _profile_interval(d, d_rise)
    if _at_bound(common):
        base = np.r_[np.full(cells.samples, common), d]

        def epsilon_rise(trial):
            return _loss_change(cells, base, np.r_[np.full(cells.samples, trial), d])

        profiles["epsilon"] = _profile_interval(common, epsilon_rise)
    return profiles


@kernel(overloads=((_F2, _I, _I, _F, _F, _F),), inline="always", nogil=True, cache=True)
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


@kernel(overloads=((_F2, _I1, _F1, _F),), parallel=True, nogil=True, cache=True)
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


def sample_profile_ranges(cells: Cells, rates: np.ndarray, d: float) -> tuple[tuple[float, float], ...]:
    """Library redraw ranges at fitted d and other rates, with 2 ΔNLL ≤ 2.70554."""
    with bounded_team(cells.samples):
        ranges = _sample_profile_ranges(cells.coefficients, cells.offsets, rates, d)
    return tuple((float(lo), float(hi)) for lo, hi in ranges)


def fit(cells: Cells, pilot_epsilon: float, *, start_fit=None) -> dict:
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
