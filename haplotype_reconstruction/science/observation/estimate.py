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

from ...core.kernels import kernel
from ..shared.observation import refined_maximum

__all__ = ["OutlierEstimate", "two_level_rate", "rate_grid", "refined_maximum"]


def rate_grid(low: float, high: float, points: int) -> np.ndarray:
    """float64[points] log-spaced rates from ``low`` to ``high``."""
    return np.exp(np.linspace(math.log(low), math.log(high), int(points)))


@kernel(
    overloads="f64[2]:ro, i64[1]:ro*2, f64[1]*2",
    cache=True,
    parallel=True,
    nogil=True,
)
def _scan_pairs(units, first, second, log_likelihood, share):
    """For each grid pair (first[k] < second[k]): the maximised two-level log likelihood and its share pi.

    Precomputes ``p0[u] = exp(-max(t, 0))``, ``diff[u] = exp(min(t, 0)) - p0[u]``, and ``m_base[u] = max(ui, uj)``
    once per pair (overflow-safe and cancellation-free via ``expm1``), solves the strictly concave 1D root via
    safeguarded Newton-bisection, and evaluates the final log-likelihood without extra ``exp()`` calls.
    """
    n_units = units.shape[0]
    for k in prange(first.shape[0]):
        i = first[k]
        j = second[k]
        low = 1e-12
        high = 1.0 - 1e-12
        p0 = np.empty(n_units, dtype=np.float64)
        diff = np.empty(n_units, dtype=np.float64)
        m_base = np.empty(n_units, dtype=np.float64)
        d_low = 0.0
        d_high = 0.0
        for u in range(n_units):
            ui = units[u, i]
            uj = units[u, j]
            t = uj - ui
            if t > 0.0:
                a0 = math.exp(-t)
                df = -math.expm1(-t)
                m_base[u] = uj
            else:
                a0 = 1.0
                df = math.expm1(t)
                m_base[u] = ui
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
            total += m_base[u] + math.log(p0[u] + pi * diff[u])
        log_likelihood[k] = total
        share[k] = pi


@dataclass(frozen=True)
class OutlierEstimate:
    """The two-level estimate and what it rests on."""

    outlier_rate: float  # eps of explained units, at least floor
    unexplained_rate: float  # eps_bad
    unexplained_share: float  # pi
    one_rate: float  # the one-rate maximum on the grid
    floor: float  # 0.5 / cells
    cells: int
    units: int
    gain: float  # two-level over one-rate log likelihood (nats)
    surface: tuple[float, ...]  # one-rate log likelihood on the grid (relative to its maximum)


def two_level_rate(units: np.ndarray, cells: int, grid: np.ndarray, fallback: float) -> OutlierEstimate:
    """The two-level estimate (module docstring) from unit log likelihoods ``units`` float64[M, G] on ``grid``;
    ``cells`` the observed cells of known states they sum over. Without any unit (a run too small or sparse for the
    pilot) the estimate is ``fallback`` (the pilot's declared start rate), published with zero units. The floor
    0.5 / cells is a regularising lower bound against a zero estimate, not a confidence bound."""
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
    first, second = np.triu_indices(len(grid), k=1)
    first = np.ascontiguousarray(first, dtype=np.int64)
    second = np.ascontiguousarray(second, dtype=np.int64)
    if len(first) == 0:
        rate, bad, pi, gain = float(grid[j1]), float(grid[j1]), 0.0, 0.0
    else:
        log_likelihood = np.empty(len(first))
        share = np.empty(len(first))
        frozen = units.copy()
        frozen.flags.writeable = False
        first.flags.writeable = False
        second.flags.writeable = False
        _scan_pairs(frozen, first, second, log_likelihood, share)
        best = int(np.argmax(log_likelihood))  # pairs ascend in (eps, eps_bad): the first maximum has the smaller rates
        if log_likelihood[best] <= single[j1]:
            rate, bad, pi, gain = float(grid[j1]), float(grid[j1]), 0.0, 0.0
        else:
            rate, bad, pi = float(grid[first[best]]), float(grid[second[best]]), float(share[best])
            gain = float(log_likelihood[best] - single[j1])
    return OutlierEstimate(
        max(rate, floor), bad, pi, float(grid[j1]), floor, n_cells, int(units.shape[0]), gain,
        tuple(float(v) for v in single - single[j1]),
    )
