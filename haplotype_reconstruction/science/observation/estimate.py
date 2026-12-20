"""The run's outlier rate before the calibration barrier, from the pilot's strict fits.

Outlier rate (ADVICE2 section 8 and its notes of 08:45 and 09:12). The rate is the one-rate maximum
likelihood over every known-state cell of the pilot blocks' STRICT fits (fits at the numerical lower bound of
the rate, so that no fit tolerates the discordance it is asked to measure), at least 0.5 / cells. The two-level
mixture below (units "explained" at eps or "unexplained" at a larger rate) is published beside it as a diagnostic:
it is not identified once the panel is good.

    maximise  sum_u log[(1 - pi) L_u(eps) + pi L_u(eps_bad)]   over eps < eps_bad on the grid and pi in (0, 1)

(for each pair of grid rates pi is the maximiser of a concave function, found by safeguarded Newton on precomputed
per-unit ratios; pairs are scanned in parallel). Ties go to the smaller rate.

"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import prange

from ...core.kernels import bounded_team, kernel
from ..shared.observation import refined_maximum

__all__ = ["OutlierEstimate", "two_level_rate", "rate_grid", "refined_maximum", "smooth_one_rate"]


def _quad_vertex_1d(
    x_m: float,
    x_0: float,
    x_p: float,
    f_m: float,
    f_0: float,
    f_p: float,
    *,
    lo_frac: float = 0.5,
    hi_frac: float = 0.5,
) -> tuple[float, float]:
    """Parabolic vertex and peak value through three ascending coordinates ``x_m < x_0 < x_p``,
    clamped to ``[x_0 - lo_frac * h1, x_0 + hi_frac * h2]`` (falls back to ``(x_0, f_0)`` unless strictly concave)."""
    h1 = x_0 - x_m
    h2 = x_p - x_0
    if not (h1 > 0.0 and h2 > 0.0):
        return x_0, f_0
    slope = (h1 * h1 * f_p - h2 * h2 * f_m + (h2 * h2 - h1 * h1) * f_0) / (h1 * h2 * (h1 + h2))
    curvature = 2.0 * ((f_p - f_0) / h2 - (f_0 - f_m) / h1) / (h1 + h2)
    if not (curvature < 0.0):
        return x_0, f_0
    dx = min(max(-slope / curvature, -lo_frac * h1), hi_frac * h2)
    return x_0 + dx, f_0 + slope * dx + 0.5 * curvature * dx * dx


def smooth_one_rate(grid: np.ndarray, total: np.ndarray) -> tuple[float, float]:
    """Continuous one-rate maximum over ``grid`` with Boltzmann mode averaging across competing local peaks (D03-59).

    Returns ``(rate, peak_ll)``. Matches ``refined_maximum(grid, total, best)`` on unimodal surfaces, returns
    ``grid[0]`` on flat surfaces, and transitions smoothly across competing modes when a profile is bimodal.
    """
    grid = np.asarray(grid, dtype=np.float64)
    total = np.asarray(total, dtype=np.float64)
    g = len(grid)
    if g == 0:
        return 0.0, 0.0
    if g == 1 or float(np.max(total) - np.min(total)) <= 1e-12:
        return float(grid[0]), float(total[0])
    modes: list[tuple[float, float]] = []
    for m in range(g):
        left_ok = (m == 0) or (total[m] >= total[m - 1])
        right_ok = (m == g - 1) or (total[m] >= total[m + 1])
        if not (left_ok and right_ok):
            continue
        if 0 < m < g - 1:
            if grid[m - 1] > 0.0 and grid[m] > 0.0 and grid[m + 1] > 0.0:
                vx, peak = _quad_vertex_1d(
                    math.log(grid[m - 1]),
                    math.log(grid[m]),
                    math.log(grid[m + 1]),
                    float(total[m - 1]),
                    float(total[m]),
                    float(total[m + 1]),
                )
                rate_m = math.exp(vx)
            else:
                rate_m, peak = _quad_vertex_1d(
                    float(grid[m - 1]),
                    float(grid[m]),
                    float(grid[m + 1]),
                    float(total[m - 1]),
                    float(total[m]),
                    float(total[m + 1]),
                )
        else:
            rate_m, peak = float(grid[m]), float(total[m])
        modes.append((rate_m, peak))
    if not modes:
        best = int(np.argmax(total))
        return refined_maximum(grid, total, best), float(total[best])
    max_peak = max(pk for _, pk in modes)
    if len(modes) == 1:
        return modes[0]
    active = [(r, math.exp(pk - max_peak)) for r, pk in modes if pk >= max_peak - 30.0]
    w_sum = sum(w for _, w in active)
    if all(r > 0.0 for r, _ in active):
        rate = math.exp(sum(w * math.log(r) for r, w in active) / w_sum)
    else:
        rate = sum(w * r for r, w in active) / w_sum
    return float(rate), float(max_peak)


def rate_grid(low: float, high: float, points: int) -> np.ndarray:
    """float64[points] log-spaced rates from ``low`` to ``high``."""
    return np.exp(np.linspace(math.log(low), math.log(high), int(points)))


# Cap per-thread (p0, diff) float64 cache at 32,768 units (512 KiB/thread, ~38 MiB at T=76; AUDIT-05:157).
_UNIT_CACHE_LIMIT = 32_768


@kernel(
    overloads="f64[2]:ro, i64[1]:ro*2, f64[1]*2",
    cache=True,
    parallel=True,
    nogil=True,
)
def _scan_pairs(units, first, second, log_likelihood, share):
    """For each grid pair (first[k] < second[k]): the maximised two-level log likelihood and its share pi.

    When ``n_units <= _UNIT_CACHE_LIMIT``, caches ``p0[u] = exp(-max(t, 0))`` and
    ``diff[u] = exp(min(t, 0)) - p0[u]`` (omitting ``m_base``, recomputed inline in the final sum).
    Above the limit, streams directly from ``units`` in O(1) per-thread scratch with identical arithmetic
    and summation order (overflow-safe and cancellation-free via ``expm1``).
    """
    n_units = units.shape[0]
    cache_ratios = n_units <= _UNIT_CACHE_LIMIT
    for k in prange(first.shape[0]):
        i = first[k]
        j = second[k]
        low = 1e-12
        high = 1.0 - 1e-12
        d_low = 0.0
        d_high = 0.0
        if cache_ratios:
            p0 = np.empty(n_units, dtype=np.float64)
            diff = np.empty(n_units, dtype=np.float64)
            for u in range(n_units):
                t = units[u, j] - units[u, i]
                if t > 0.0:
                    a0 = math.exp(-t)
                    df = -math.expm1(-t)
                else:
                    a0 = 1.0
                    df = math.expm1(t)
                p0[u] = a0
                diff[u] = df
                d_low += df / (a0 + low * df)
                d_high += df / (a0 + high * df)
            if d_low <= 0.0:
                pi = low
            elif d_high >= 0.0:
                pi = high
            else:
                pi = 0.5 * (low + high)
                for _ in range(60):
                    g = 0.0
                    h = 0.0
                    for u in range(n_units):
                        q = diff[u] / (p0[u] + pi * diff[u])
                        g += q
                        h -= q * q
                    if g > 0.0:
                        low = pi
                    elif g < 0.0:
                        high = pi
                    else:
                        break
                    if high - low <= 1e-15:
                        pi = 0.5 * (low + high)
                        break
                    if h < 0.0:
                        cand = pi - g / h
                        if cand > low and cand < high:
                            if abs(cand - pi) <= 1e-15:
                                pi = cand
                                break
                            pi = cand
                            continue
                    pi = 0.5 * (low + high)
            total = 0.0
            for u in range(n_units):
                ui = units[u, i]
                uj = units[u, j]
                m_u = uj if uj > ui else ui
                total += m_u + math.log(p0[u] + pi * diff[u])
        else:
            for u in range(n_units):
                t = units[u, j] - units[u, i]
                if t > 0.0:
                    a0 = math.exp(-t)
                    df = -math.expm1(-t)
                else:
                    a0 = 1.0
                    df = math.expm1(t)
                d_low += df / (a0 + low * df)
                d_high += df / (a0 + high * df)
            if d_low <= 0.0:
                pi = low
            elif d_high >= 0.0:
                pi = high
            else:
                pi = 0.5 * (low + high)
                for _ in range(60):
                    g = 0.0
                    h = 0.0
                    for u in range(n_units):
                        t = units[u, j] - units[u, i]
                        if t > 0.0:
                            a0 = math.exp(-t)
                            df = -math.expm1(-t)
                        else:
                            a0 = 1.0
                            df = math.expm1(t)
                        q = df / (a0 + pi * df)
                        g += q
                        h -= q * q
                    if g > 0.0:
                        low = pi
                    elif g < 0.0:
                        high = pi
                    else:
                        break
                    if high - low <= 1e-15:
                        pi = 0.5 * (low + high)
                        break
                    if h < 0.0:
                        cand = pi - g / h
                        if cand > low and cand < high:
                            if abs(cand - pi) <= 1e-15:
                                pi = cand
                                break
                            pi = cand
                            continue
                    pi = 0.5 * (low + high)
            total = 0.0
            for u in range(n_units):
                ui = units[u, i]
                uj = units[u, j]
                t = uj - ui
                if t > 0.0:
                    a0 = math.exp(-t)
                    df = -math.expm1(-t)
                    m_u = uj
                else:
                    a0 = 1.0
                    df = math.expm1(t)
                    m_u = ui
                total += m_u + math.log(a0 + pi * df)
        log_likelihood[k] = total
        share[k] = pi


@dataclass(frozen=True)
class OutlierEstimate:
    """The two-level estimate and what it rests on."""

    outlier_rate: float  # raw fitted eps of explained units
    unexplained_rate: float  # eps_bad
    unexplained_share: float  # pi
    one_rate: float  # the smoothed one-rate estimate
    floor: float  # 0.5 / cells
    cells: int
    units: int
    gain: float  # two-level over one-rate log likelihood (nats)
    surface: tuple[float, ...]  # one-rate log likelihood on the grid (relative to its maximum)


def two_level_rate(units: np.ndarray, cells: int, grid: np.ndarray, fallback: float) -> OutlierEstimate:
    """The two-level estimate (module docstring) from unit log likelihoods ``units`` float64[M, G] on ``grid``;
    ``cells`` the observed cells of known states they sum over. Without any unit (a run too small or sparse for the
    pilot) the estimate is ``fallback`` (the production caller supplies the smoothed one-rate estimate).
    Report the floor min(0.5 / max(cells, 1), grid[-1]) separately so the rates, share
    and gain describe the same fit. The floor has no role in a zero-unit fallback."""
    units = np.ascontiguousarray(units, dtype=np.float64)
    grid = np.asarray(grid, dtype=np.float64)
    n_cells = int(cells)
    if units.shape[0] == 0 or n_cells <= 0:
        floor = min(0.5 / max(n_cells, 1), float(grid[-1])) if grid.size else 0.5 / max(n_cells, 1)
        return OutlierEstimate(float(fallback), float(fallback), 0.0, float(fallback), floor, 0, 0, 0.0,
                               tuple(0.0 for _ in grid))
    if not np.all(np.isfinite(units)):
        raise ValueError("unit log-likelihoods must be finite")
    floor = min(0.5 / n_cells, float(grid[-1]))
    single = units.sum(axis=0)
    j1 = int(np.argmax(single))  # first maximum: the smaller rate
    one_rate, _ = smooth_one_rate(grid, single)
    g_len = len(grid)
    first, second = np.triu_indices(g_len, k=1)
    first = np.ascontiguousarray(first, dtype=np.int64)
    second = np.ascontiguousarray(second, dtype=np.int64)
    if len(first) == 0:
        rate, bad, pi, gain = one_rate, one_rate, 0.0, 0.0
    else:
        log_likelihood = np.empty(len(first))
        share = np.empty(len(first))
        frozen = units.view()
        frozen.flags.writeable = False
        first.flags.writeable = False
        second.flags.writeable = False
        with bounded_team(max(1, len(first))):
            _scan_pairs(frozen, first, second, log_likelihood, share)
        best = int(np.argmax(log_likelihood))  # pairs ascend in (eps, eps_bad): the first maximum has the smaller rates
        if log_likelihood[best] <= single[j1] + 1e-12:
            rate, bad, pi, gain = one_rate, one_rate, 0.0, 0.0
        else:
            # Continuous 2D log-parabolic refinement of (outlier_rate, unexplained_rate, share, gain)
            # removing discrete grid-quantization cliffs while guaranteeing rate < bad strictly (D03-59).
            ll_mat = np.full((g_len, g_len), -np.inf, dtype=np.float64)
            pi_mat = np.zeros((g_len, g_len), dtype=np.float64)
            ll_mat[first, second] = log_likelihood
            pi_mat[first, second] = share
            # Populate exact diagonal ll_mat[k, k] == single[k] so adjacent optima (j0 == i0 + 1) refine
            # smoothly via 1D boundary parabolic interpolation without snapping back to the grid (m4 / D03-59).
            for diag_k in range(g_len):
                ll_mat[diag_k, diag_k] = float(single[diag_k])
            i0 = int(first[best])
            j0 = int(second[best])
            adjacent = j0 == i0 + 1
            y_center = float(ll_mat[i0, j0])
            use_log = bool(np.all(grid > 0.0))
            coords = np.log(grid) if use_log else grid
            cx_i = float(coords[i0])
            cx_j = float(coords[j0])
            di_frac = 0.0
            dj_frac = 0.0
            ll_peak = y_center
            if 0 < i0 < j0:
                ym, y0, yp = float(ll_mat[i0 - 1, j0]), y_center, float(ll_mat[i0 + 1, j0])
                vx_i, pk_i = _quad_vertex_1d(
                    float(coords[i0 - 1]),
                    cx_i,
                    float(coords[i0 + 1]),
                    ym,
                    y0,
                    yp,
                    hi_frac=0.45 if adjacent else 0.5,
                )
                if vx_i > cx_i:
                    di_frac = (vx_i - cx_i) / (float(coords[i0 + 1]) - cx_i)
                elif vx_i < cx_i:
                    di_frac = (vx_i - cx_i) / (cx_i - float(coords[i0 - 1]))
                cx_i = vx_i
                ll_peak += pk_i - y0
            if i0 < j0 < g_len - 1:
                zm, z0, zp = float(ll_mat[i0, j0 - 1]), y_center, float(ll_mat[i0, j0 + 1])
                vx_j, pk_j = _quad_vertex_1d(
                    float(coords[j0 - 1]),
                    cx_j,
                    float(coords[j0 + 1]),
                    zm,
                    z0,
                    zp,
                    lo_frac=0.45 if adjacent else 0.5,
                )
                if vx_j > cx_j:
                    dj_frac = (vx_j - cx_j) / (float(coords[j0 + 1]) - cx_j)
                elif vx_j < cx_j:
                    dj_frac = (vx_j - cx_j) / (cx_j - float(coords[j0 - 1]))
                cx_j = vx_j
                ll_peak += pk_j - z0
            raw_rate = float(grid[i0]) if di_frac == 0.0 else (math.exp(cx_i) if use_log else cx_i)
            raw_bad = float(grid[j0]) if dj_frac == 0.0 else (math.exp(cx_j) if use_log else cx_j)
            pi_val = float(pi_mat[i0, j0])
            if di_frac > 0.0 and not adjacent:
                pi_val += di_frac * (float(pi_mat[i0 + 1, j0]) - float(pi_mat[i0, j0]))
            elif di_frac < 0.0:
                pi_val += (-di_frac) * (float(pi_mat[i0 - 1, j0]) - float(pi_mat[i0, j0]))
            if dj_frac > 0.0:
                pi_val += dj_frac * (float(pi_mat[i0, j0 + 1]) - float(pi_mat[i0, j0]))
            elif dj_frac < 0.0 and not adjacent:
                pi_val += (-dj_frac) * (float(pi_mat[i0, j0 - 1]) - float(pi_mat[i0, j0]))
            pi_val = float(min(max(pi_val, 1e-12), 1.0 - 1e-12))
            gain = max(0.0, float(ll_peak - float(single[j1])))
            # Smooth C^1 transition into the degenerate one-rate limit as gain -> 0+ over [0, 0.5] nats.
            if gain <= 0.0:
                rate, bad, pi = one_rate, one_rate, 0.0
            elif gain < 0.5:
                u_g = gain / 0.5
                w_g = u_g * u_g * (3.0 - 2.0 * u_g)
                if use_log and one_rate > 0.0:
                    c_one = math.log(one_rate)
                    rate = math.exp((1.0 - w_g) * c_one + w_g * math.log(raw_rate))
                    bad = math.exp((1.0 - w_g) * c_one + w_g * math.log(raw_bad))
                else:
                    rate = (1.0 - w_g) * one_rate + w_g * raw_rate
                    bad = (1.0 - w_g) * one_rate + w_g * raw_bad
                pi = w_g * pi_val
            else:
                rate, bad, pi = raw_rate, raw_bad, pi_val
    return OutlierEstimate(
        float(rate), float(bad), float(pi), float(one_rate), floor, n_cells, int(units.shape[0]), float(gain),
        tuple(float(v) for v in single - single[j1]),
    )
