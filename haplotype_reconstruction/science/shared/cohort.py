"""Evidence and painting cohort genotype laws for the observation redraw.

At each site, evidence estimates an unconstrained dosage law by EM over the
observed libraries in the founder view. The update adds COHORT_PRIOR per
class, giving the MAP estimate under a Dirichlet(1 + COHORT_PRIOR) prior.
The production law reruns the same update excluding each scored library,
starting at the full-cohort solution. A library outside the founder view
or unobserved at this site already has no contribution to remove.

A painting instead supplies its posterior dosage law for every library,
including libraries without reads at the site. Averaging the other
libraries' laws needs neither an evidence EM nor pseudo-counts.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import prange

from ...contracts.likelihoods import gather_likelihoods, likelihood_window_sites
from ...contracts.observations import gather_observed
from ...core.concurrency import live_threads
from ...core.kernels import bounded_team, kernel
from .observation import _column_indices
from .parameters import UNIFORM_HOMOZYGOTE

COHORT_PRIOR = 0.5
"""Pseudo-observations per genotype class, preserving a positive law even with no observations."""
COHORT_MAX_ITERATIONS = 500
"""Upper bound on the EM updates of one site (iterations)."""
COHORT_TOLERANCE = 1e-10
"""Stop when the L1 change in the three probabilities falls below this value."""


@kernel(overloads="f64[2], i64, f64*4", cache=True, nogil=True)
def _simplex_loss(rows, count, prior, q0, q1, q2):
    loss = -prior * (np.log(q0) + np.log(q1) + np.log(q2))
    for n in range(count):
        loss -= np.log(q0 * rows[n, 0] + q1 * rows[n, 1] + q2 * rows[n, 2])
    return loss


@kernel(overloads="f64[2], i64, f64*5", cache=True, nogil=True)
def _simplex_map(rows, count, prior, tolerance, q0, q1, q2):
    """Damped Newton on two free probabilities of the strictly convex negative log posterior."""
    loss = _simplex_loss(rows, count, prior, q0, q1, q2)
    for _ in range(100):
        h22 = prior / (q2 * q2)
        h00, h01, h11 = prior / (q0 * q0) + h22, h22, prior / (q1 * q1) + h22
        g0, g1 = prior / q2 - prior / q0, prior / q2 - prior / q1
        for n in range(count):
            l0, l1, l2 = rows[n]
            inv = 1.0 / (q0 * l0 + q1 * l1 + q2 * l2)
            a, b = (l0 - l2) * inv, (l1 - l2) * inv
            g0 -= a
            g1 -= b
            h00 += a * a
            h01 += a * b
            h11 += b * b
        determinant = h00 * h11 - h01 * h01
        step0 = (h01 * g1 - h11 * g0) / determinant
        step1 = (h01 * g0 - h00 * g1) / determinant
        step2 = -step0 - step1
        if abs(step0) + abs(step1) + abs(step2) <= tolerance:
            return q0, q1, q2
        scale = 1.0
        if step0 < 0:
            scale = min(scale, -0.99 * q0 / step0)
        if step1 < 0:
            scale = min(scale, -0.99 * q1 / step1)
        if step2 < 0:
            scale = min(scale, -0.99 * q2 / step2)
        slope = g0 * step0 + g1 * step1
        slack = 8 * np.finfo(np.float64).eps * max(1.0, abs(loss))
        while scale > 1e-12:
            p0, p1, p2 = q0 + scale * step0, q1 + scale * step1, q2 + scale * step2
            trial = _simplex_loss(rows, count, prior, p0, p1, p2)
            if trial <= loss + 1e-4 * scale * slope + slack:
                q0, q1, q2, loss = p0, p1, p2, trial
                break
            scale *= 0.5
        else:
            break
    raise ValueError("evidence simplex MAP failed to converge")


@kernel(overloads="f64[2], i64, f64*5", cache=True, nogil=True)
def _newton_fast(rows, count, prior, tolerance, q0, q1, q2):
    """Fast undamped 2x2 Newton on the strictly convex negative log posterior from an interior start.

    Returns (q0, q1, q2, converged). Verifies positive-definite Hessian, interior feasibility, and
    monotone step contraction after warm-up; returns converged=False immediately on any boundary
    exit or stall so the caller falls back to damped Newton / EM.
    """
    if count == 0:
        return 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, True
    q_floor = 0.5 * prior / (count + 3.0 * prior)
    prev_step = np.inf
    for it in range(12):
        h22 = prior / (q2 * q2)
        h00 = prior / (q0 * q0) + h22
        h01 = h22
        h11 = prior / (q1 * q1) + h22
        g0 = prior / q2 - prior / q0
        g1 = prior / q2 - prior / q1
        for n in range(count):
            l0 = rows[n, 0]
            l1 = rows[n, 1]
            l2 = rows[n, 2]
            z = q0 * l0 + q1 * l1 + q2 * l2
            if not (z > 0.0):
                return q0, q1, q2, False
            inv = 1.0 / z
            a = (l0 - l2) * inv
            b = (l1 - l2) * inv
            g0 -= a
            g1 -= b
            h00 += a * a
            h01 += a * b
            h11 += b * b
        det = h00 * h11 - h01 * h01
        if not (det > 0.0 and np.isfinite(det)):
            return q0, q1, q2, False
        step0 = (h01 * g1 - h11 * g0) / det
        step1 = (h01 * g0 - h00 * g1) / det
        step2 = -step0 - step1
        step_norm = abs(step0) + abs(step1) + abs(step2)
        if not np.isfinite(step_norm):
            return q0, q1, q2, False
        # Squared Newton decrement g^T H^{-1} g = -g^T step >= 0 for minimizing negative log posterior.
        newton_dec = -(g0 * step0 + g1 * step1)
        if not (newton_dec >= 0.0 and np.isfinite(newton_dec)):
            return q0, q1, q2, False
        p0 = q0 + step0
        p1 = q1 + step1
        p2 = q2 + step2
        if p0 <= 0.0 or p1 <= 0.0 or p2 <= 0.0:
            return q0, q1, q2, False
        total = p0 + p1 + p2
        p0 /= total
        p1 /= total
        p2 /= total
        if (
            step_norm <= tolerance
            and newton_dec <= tolerance
            and p0 >= q_floor
            and p1 >= q_floor
            and p2 >= q_floor
        ):
            return p0, p1, p2, True
        if it >= 2 and step_norm >= prev_step:
            return q0, q1, q2, False
        prev_step = step_norm
        q0, q1, q2 = p0, p1, p2
    return q0, q1, q2, False


@kernel(overloads="f64[2], i64, i64, f64, i64, f64*4", cache=True, nogil=True)
def _fit_site(rows, count, omit, prior, iterations, tolerance, q0, q1, q2):
    """One EM trajectory on compact observed rows with damped Newton fallback; omit is count for the full fit."""
    denominator = count - (omit < count) + 3.0 * prior
    # Swap the omitted row past the scan, then restore it for the next fit.
    last = count - 1
    if omit < count:
        for g in range(3):
            rows[omit, g], rows[last, g] = rows[last, g], rows[omit, g]
        last -= 1
    capped = True
    for _ in range(iterations):
        post0, post1, post2 = prior, prior, prior
        for n in range(last + 1):
            w0 = q0 * rows[n, 0]
            w1 = q1 * rows[n, 1]
            w2 = q2 * rows[n, 2]
            z = w0 + w1 + w2
            inv = 1.0 / z
            post0 += w0 * inv
            post1 += w1 * inv
            post2 += w2 * inv
        n0, n1, n2 = post0 / denominator, post1 / denominator, post2 / denominator
        change = abs(n0 - q0) + abs(n1 - q1) + abs(n2 - q2)
        q0, q1, q2 = n0, n1, n2
        if change < tolerance:
            capped = False
            break
    if capped:
        q0, q1, q2 = _simplex_map(rows, last + 1, prior, tolerance, q0, q1, q2)
    if omit < count:
        for g in range(3):
            rows[omit, g], rows[count - 1, g] = rows[count - 1, g], rows[omit, g]
    return q0, q1, q2, capped


@kernel(overloads="f64[2], f64[1], i64, f64*6", cache=True, nogil=True)
def _newton_weighted(urows, weights, n_u, total_w, prior, tolerance, q0, q1, q2):
    """Fast undamped 2x2 Newton on deduplicated weighted rows (same objective as _newton_fast)."""
    if total_w <= 0.0:
        return 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, True
    q_floor = 0.5 * prior / (total_w + 3.0 * prior)
    prev_step = np.inf
    for it in range(12):
        h22 = prior / (q2 * q2)
        h00 = prior / (q0 * q0) + h22
        h01 = h22
        h11 = prior / (q1 * q1) + h22
        g0 = prior / q2 - prior / q0
        g1 = prior / q2 - prior / q1
        for u in range(n_u):
            w = weights[u]
            if w <= 0.0:
                continue
            l0 = urows[u, 0]
            l1 = urows[u, 1]
            l2 = urows[u, 2]
            z = q0 * l0 + q1 * l1 + q2 * l2
            if not (z > 0.0):
                return q0, q1, q2, False
            inv = 1.0 / z
            a = (l0 - l2) * inv
            b = (l1 - l2) * inv
            g0 -= w * a
            g1 -= w * b
            h00 += w * a * a
            h01 += w * a * b
            h11 += w * b * b
        det = h00 * h11 - h01 * h01
        if not (det > 0.0 and np.isfinite(det)):
            return q0, q1, q2, False
        step0 = (h01 * g1 - h11 * g0) / det
        step1 = (h01 * g0 - h00 * g1) / det
        step2 = -step0 - step1
        step_norm = abs(step0) + abs(step1) + abs(step2)
        if not np.isfinite(step_norm):
            return q0, q1, q2, False
        newton_dec = -(g0 * step0 + g1 * step1)
        if not (newton_dec >= 0.0 and np.isfinite(newton_dec)):
            return q0, q1, q2, False
        p0 = q0 + step0
        p1 = q1 + step1
        p2 = q2 + step2
        if p0 <= 0.0 or p1 <= 0.0 or p2 <= 0.0:
            return q0, q1, q2, False
        total = p0 + p1 + p2
        p0 /= total
        p1 /= total
        p2 /= total
        if (
            step_norm <= tolerance
            and newton_dec <= tolerance
            and p0 >= q_floor
            and p1 >= q_floor
            and p2 >= q_floor
        ):
            return p0, p1, p2, True
        if it >= 2 and step_norm >= prev_step:
            return q0, q1, q2, False
        prev_step = step_norm
        q0, q1, q2 = p0, p1, p2
    return q0, q1, q2, False


@kernel(overloads="f64[3], b[2], i64, f64[2], i64[1]", cache=True, nogil=True)
def _observed_rows(likelihoods, observed, site, rows, index):
    """Gather a site's observed rows once for all EM trajectories, rescaling subnormal/huge triples."""
    count = 0
    for n in range(len(rows)):
        index[n] = -1
        if observed[n, site]:
            l0 = likelihoods[n, site, 0]
            l1 = likelihoods[n, site, 1]
            l2 = likelihoods[n, site, 2]
            top = l0 if l0 >= l1 else l1
            if l2 > top:
                top = l2
            # A zero row carries no information about the genotype probabilities.
            if top > 0.0 and (l0 + l1 + l2 > 0.0):
                if top < 1e-100 or top > 1e100:
                    l0 /= top
                    l1 /= top
                    l2 /= top
                rows[count, 0] = l0
                rows[count, 1] = l1
                rows[count, 2] = l2
                index[n] = count
                count += 1
    return count


@kernel(overloads="f64*20", cache=True, nogil=True, inline="always")
def _newton_taylor_loo_deg2(
    m10, m01, m20, m11, m02, m30, m21, m12, m03,
    q0, q1, q2, am, bm, prior, tolerance, q_floor, s_a, s_b, a_max_b_max_sum,
):
    """Fast register-only certified degree-2 2D Taylor LOO Newton (O(1), zero array allocs).

    Certified by the exact remainder bound ``rem_fac = nrho^3 / (1 - nrho)`` (sufficient whenever ``N >= ~150``);
    returns ``ok=False`` whenever higher order or exact Newton is needed.
    """
    if q0 <= 0.0 or q1 <= 0.0 or q2 <= 0.0:
        return q0, q1, q2, False
    d0 = 0.0
    d1 = 0.0
    for _ in range(6):
        p0 = q0 + d0
        p1 = q1 + d1
        p2 = q2 - d0 - d1
        if p0 <= 0.0 or p1 <= 0.0 or p2 <= 0.0:
            return q0, q1, q2, False
        rho = abs(d0) / q0
        r1 = abs(d1) / q1
        r2 = abs(d0 + d1) / q2
        if r1 > rho:
            rho = r1
        if r2 > rho:
            rho = r2
        if rho > 0.02 or a_max_b_max_sum * (abs(d0) + abs(d1)) > 0.4:
            return q0, q1, q2, False
        zm = 1.0 + am * d0 + bm * d1
        if not (zm > 0.0):
            return q0, q1, q2, False
        # Degree-2 Taylor of data gradient (-sum (a_k, b_k) / (1 + a_k d0 + b_k d1)):
        # d=0: -m10, -m01; d=1: +(d0 m20 + d1 m11), +(d0 m11 + d1 m02);
        # d=2: -(d0^2 m30 + 2 d0 d1 m21 + d1^2 m12), -(d0^2 m21 + 2 d0 d1 m12 + d1^2 m03)
        d00 = d0 * d0
        d01 = 2.0 * d0 * d1
        d11 = d1 * d1
        gd0 = -m10 + (d0 * m20 + d1 * m11) - (d00 * m30 + d01 * m21 + d11 * m12)
        gd1 = -m01 + (d0 * m11 + d1 * m02) - (d00 * m21 + d01 * m12 + d11 * m03)
        # Degree-1 Taylor of data Hessian:
        hd00 = m20 - 2.0 * (d0 * m30 + d1 * m21)
        hd01 = m11 - 2.0 * (d0 * m21 + d1 * m12)
        hd11 = m02 - 2.0 * (d0 * m12 + d1 * m03)
        inv_zm = 1.0 / zm
        amp = am * inv_zm
        bmp = bm * inv_zm
        g0 = (prior / p2 - prior / p0) + gd0 + amp
        g1 = (prior / p2 - prior / p1) + gd1 + bmp
        h22 = prior / (p2 * p2)
        h00 = prior / (p0 * p0) + h22 + hd00 - amp * amp
        h01 = h22 + hd01 - amp * bmp
        h11 = prior / (p1 * p1) + h22 + hd11 - bmp * bmp
        det = h00 * h11 - h01 * h01
        if not (det > 0.0 and np.isfinite(det)):
            return q0, q1, q2, False
        step0 = (h01 * g1 - h11 * g0) / det
        step1 = (h01 * g0 - h00 * g1) / det
        step2 = -step0 - step1
        step_norm = abs(step0) + abs(step1) + abs(step2)
        newton_dec = -(g0 * step0 + g1 * step1)
        if not (np.isfinite(step_norm) and newton_dec >= 0.0 and np.isfinite(newton_dec)):
            return q0, q1, q2, False
        d0 += step0
        d1 += step1
        np0 = q0 + d0
        np1 = q1 + d1
        np2 = q2 - d0 - d1
        if np0 <= 0.0 or np1 <= 0.0 or np2 <= 0.0:
            return q0, q1, q2, False
        if (
            step_norm <= tolerance
            and newton_dec <= tolerance
            and np0 >= q_floor
            and np1 >= q_floor
            and np2 >= q_floor
        ):
            nrho = abs(d0) / q0
            nr1 = abs(d1) / q1
            nr2 = abs(d0 + d1) / q2
            if nr1 > nrho:
                nrho = nr1
            if nr2 > nrho:
                nrho = nr2
            if nrho <= 0.02 and a_max_b_max_sum * (abs(d0) + abs(d1)) <= 0.4:
                rem_fac = (nrho * nrho * nrho) / (1.0 - nrho)
                rem0 = s_a * rem_fac
                rem1 = s_b * rem_fac
                e0 = (abs(h11) * rem0 + abs(h01) * rem1) / det
                e1 = (abs(h01) * rem0 + abs(h00) * rem1) / det
                if np.isfinite(e0 + e1) and 4.0 * (e0 + e1) <= tolerance:
                    tot = np0 + np1 + np2
                    return np0 / tot, np1 / tot, np2 / tot, True
            return q0, q1, q2, False
    return q0, q1, q2, False


@kernel(overloads="f64[2], f64[2], f64*12", cache=True, nogil=True)
def _newton_taylor_loo(moments, binom, q0, q1, q2, am, bm, prior, tolerance, q_floor, s_a, s_b, a_max, b_max):
    """O(1) LOO 2x2 Newton via degree-6 2D Taylor expansion of the data gradient at pivoted q* (q2 >= 1/3).

    Returns (p0, p1, p2, ok) in pivoted coordinates. Accepts only when relative shift rho <= 0.05,
    a_max*|d0| + b_max*|d1| <= 0.4, Newton converges strictly inside the q_floor simplex, and the rigorous
    a posteriori remainder bound ||H^{-1} rem_grad||_1 <= tolerance (<< float32 ULP); otherwise returns
    ok=False so the caller runs exact _newton_fast / _newton_weighted.
    """
    if q0 <= 0.0 or q1 <= 0.0 or q2 <= 0.0:
        return q0, q1, q2, False
    d0 = 0.0
    d1 = 0.0
    pd0 = np.empty(7, dtype=np.float64)
    pd1 = np.empty(7, dtype=np.float64)
    for _ in range(8):
        p0 = q0 + d0
        p1 = q1 + d1
        p2 = q2 - d0 - d1
        if p0 <= 0.0 or p1 <= 0.0 or p2 <= 0.0:
            return q0, q1, q2, False
        rho = abs(d0) / q0
        r1 = abs(d1) / q1
        r2 = abs(d0 + d1) / q2
        if r1 > rho:
            rho = r1
        if r2 > rho:
            rho = r2
        if rho > 0.05 or a_max * abs(d0) + b_max * abs(d1) > 0.4:
            return q0, q1, q2, False
        zm = 1.0 + am * d0 + bm * d1
        if not (zm > 0.0):
            return q0, q1, q2, False
        pd0[0] = 1.0
        pd1[0] = 1.0
        for k in range(1, 7):
            pd0[k] = pd0[k - 1] * d0
            pd1[k] = pd1[k - 1] * d1
        gd0 = 0.0
        gd1 = 0.0
        for d in range(7):
            s0 = 0.0
            s1 = 0.0
            for j in range(d + 1):
                coef = binom[d, j] * pd0[d - j] * pd1[j]
                s0 += coef * moments[d - j + 1, j]
                s1 += coef * moments[d - j, j + 1]
            if (d & 1) == 0:
                gd0 -= s0
                gd1 -= s1
            else:
                gd0 += s0
                gd1 += s1
        hd00 = 0.0
        hd01 = 0.0
        hd11 = 0.0
        for d in range(6):
            t00 = 0.0
            t01 = 0.0
            t11 = 0.0
            for j in range(d + 1):
                coef = binom[d, j] * pd0[d - j] * pd1[j]
                t00 += coef * moments[d - j + 2, j]
                t01 += coef * moments[d - j + 1, j + 1]
                t11 += coef * moments[d - j, j + 2]
            fac = float(d + 1) if (d & 1) == 0 else -float(d + 1)
            hd00 += fac * t00
            hd01 += fac * t01
            hd11 += fac * t11
        inv_zm = 1.0 / zm
        amp = am * inv_zm
        bmp = bm * inv_zm
        g0 = (prior / p2 - prior / p0) + gd0 + amp
        g1 = (prior / p2 - prior / p1) + gd1 + bmp
        h22 = prior / (p2 * p2)
        h00 = prior / (p0 * p0) + h22 + hd00 - amp * amp
        h01 = h22 + hd01 - amp * bmp
        h11 = prior / (p1 * p1) + h22 + hd11 - bmp * bmp
        det = h00 * h11 - h01 * h01
        if not (det > 0.0 and np.isfinite(det)):
            return q0, q1, q2, False
        step0 = (h01 * g1 - h11 * g0) / det
        step1 = (h01 * g0 - h00 * g1) / det
        step2 = -step0 - step1
        step_norm = abs(step0) + abs(step1) + abs(step2)
        newton_dec = -(g0 * step0 + g1 * step1)
        if not (np.isfinite(step_norm) and newton_dec >= 0.0 and np.isfinite(newton_dec)):
            return q0, q1, q2, False
        d0 += step0
        d1 += step1
        np0 = q0 + d0
        np1 = q1 + d1
        np2 = q2 - d0 - d1
        if np0 <= 0.0 or np1 <= 0.0 or np2 <= 0.0:
            return q0, q1, q2, False
        if (
            step_norm <= tolerance
            and newton_dec <= tolerance
            and np0 >= q_floor
            and np1 >= q_floor
            and np2 >= q_floor
        ):
            nrho = abs(d0) / q0
            nr1 = abs(d1) / q1
            nr2 = abs(d0 + d1) / q2
            if nr1 > nrho:
                nrho = nr1
            if nr2 > nrho:
                nrho = nr2
            if nrho <= 0.05 and a_max * abs(d0) + b_max * abs(d1) <= 0.4:
                rho2 = nrho * nrho
                rem_fac = (rho2 * rho2 * rho2 * nrho) / (1.0 - nrho)
                rem0 = s_a * rem_fac
                rem1 = s_b * rem_fac
                e0 = (abs(h11) * rem0 + abs(h01) * rem1) / det
                e1 = (abs(h01) * rem0 + abs(h00) * rem1) / det
                if np.isfinite(e0 + e1) and 4.0 * (e0 + e1) <= tolerance:
                    tot = np0 + np1 + np2
                    return np0 / tot, np1 / tot, np2 / tot, True
            return q0, q1, q2, False
    return q0, q1, q2, False


@kernel(overloads="f64[3], b[2], f64, i64, f64, f64[2], none|f32[3]:A|f32[3]", cache=True, nogil=True)
def _fit_window(likelihoods, observed, prior, iterations, tolerance, full, loo):
    """Fill full and optional leave-one-out laws using O(N) hash-deduplicated, Taylor-accelerated 2x2 Newton with
    exact rank-1 downdated Newton / EM fallback."""
    samples, width = observed.shape
    rows = np.empty((samples, 3), dtype=np.float64)
    index = np.empty(samples, dtype=np.int64)
    row_a = np.empty(samples, dtype=np.float64)
    row_b = np.empty(samples, dtype=np.float64)
    tay_a = np.empty(samples, dtype=np.float64)
    tay_b = np.empty(samples, dtype=np.float64)
    dedup_limit = samples // 2
    urows = np.empty((max(1, dedup_limit), 3), dtype=np.float64)
    weights = np.empty(max(1, dedup_limit), dtype=np.float64)
    u_first = np.empty(max(1, dedup_limit), dtype=np.int64)
    sample_u = np.empty(samples, dtype=np.int64)
    up0 = np.empty(max(1, dedup_limit), dtype=np.float64)
    up2 = np.empty(max(1, dedup_limit), dtype=np.float64)
    ht_size = np.int64(8)
    while ht_size < 2 * dedup_limit:
        ht_size <<= 1
    ht_slot = np.empty(ht_size, dtype=np.int64)
    ht_stamp = np.zeros(ht_size, dtype=np.int64)
    ht_mask = ht_size - 1
    buf_f = np.empty(3, dtype=np.float64)
    buf_u = buf_f.view(np.uint64)
    moments = np.empty((8, 8), dtype=np.float64)
    binom = np.zeros((7, 7), dtype=np.float64)
    for d in range(7):
        binom[d, 0] = 1.0
        for j in range(1, d + 1):
            binom[d, j] = binom[d - 1, j - 1] + binom[d - 1, j]
    full_caps, loo_caps, loo_fits = 0, 0, 0
    for site in range(width):
        count = _observed_rows(likelihoods, observed, site, rows, index)
        use_dedup = count >= 4 and dedup_limit >= 1
        n_u = count - count  # non-literal int64 zero so _newton_weighted uses its declared int64 overload
        if use_dedup:
            stamp = np.int64(site + 1)
            obs_seen = 0
            for n in range(samples):
                m = index[n]
                if m < 0:
                    sample_u[n] = -1
                    continue
                obs_seen += 1
                l0 = rows[m, 0]
                l1 = rows[m, 1]
                l2 = rows[m, 2]
                buf_f[0] = l0 + 0.0
                buf_f[1] = l1 + 0.0
                buf_f[2] = l2 + 0.0
                hv = (
                    buf_u[0]
                    ^ (buf_u[1] * np.uint64(0x9E3779B97F4A7C15))
                    ^ (buf_u[2] * np.uint64(0xBF58476D1CE4E5B9))
                )
                hv ^= hv >> np.uint64(30)
                hv *= np.uint64(0xBF58476D1CE4E5B9)
                hv ^= hv >> np.uint64(27)
                hv *= np.uint64(0x94D049BB133111EB)
                hv ^= hv >> np.uint64(31)
                pos = np.int64(hv) & ht_mask
                found = -1
                while ht_stamp[pos] == stamp:
                    u = ht_slot[pos]
                    if urows[u, 0] == l0 and urows[u, 1] == l1 and urows[u, 2] == l2:
                        found = u
                        break
                    pos = (pos + 1) & ht_mask
                if found >= 0:
                    weights[found] += 1.0
                    sample_u[n] = found
                elif n_u < dedup_limit:
                    urows[n_u, 0] = l0
                    urows[n_u, 1] = l1
                    urows[n_u, 2] = l2
                    weights[n_u] = 1.0
                    u_first[n_u] = m
                    ht_stamp[pos] = stamp
                    ht_slot[pos] = n_u
                    sample_u[n] = n_u
                    n_u += 1
                    # Early abort on jittered/continuous rows (>85% unique in first 32 observed rows).
                    if obs_seen == 32 and n_u >= 28 and count >= 64:
                        use_dedup = False
                        break
                else:
                    use_dedup = False
                    break
        if use_dedup:
            q0, q1, q2, ok = _newton_weighted(urows, weights, n_u, float(count), prior, tolerance, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
        else:
            q0, q1, q2, ok = _newton_fast(rows, count, prior, tolerance, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
        if not ok:
            q0, q1, q2, capped = _fit_site(rows, count, count, prior, iterations, tolerance, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
            full_caps += capped
        full[site, 0], full[site, 1], full[site, 2] = q0, q1, q2
        if loo is not None:
            if count == 0:
                for n in range(samples):
                    loo[n, site, 0], loo[n, site, 1] = q0, q2
            elif count == 1:
                for n in range(samples):
                    if index[n] >= 0:
                        loo[n, site, 0], loo[n, site, 1] = 1.0 / 3.0, 1.0 / 3.0
                    else:
                        loo[n, site, 0], loo[n, site, 1] = q0, q2
            elif use_dedup:
                h22_p = prior / (q2 * q2)
                full_h00 = prior / (q0 * q0) + h22_p
                full_h01 = h22_p
                full_h11 = prior / (q1 * q1) + h22_p
                full_g0 = prior / q2 - prior / q0
                full_g1 = prior / q2 - prior / q1
                use_taylor = n_u >= 16 and q0 > 0.0 and q1 > 0.0 and q2 > 0.0
                if q0 >= q1 and q0 >= q2:
                    u0, u1, u2 = 2, 1, 0
                    pq0, pq1, pq2 = q2, q1, q0
                elif q1 >= q2:
                    u0, u1, u2 = 0, 2, 1
                    pq0, pq1, pq2 = q0, q2, q1
                else:
                    u0, u1, u2 = 0, 1, 2
                    pq0, pq1, pq2 = q0, q1, q2
                s_a = 0.0
                s_b = 0.0
                a_max = 0.0
                b_max = 0.0
                if use_taylor:
                    for ii in range(8):
                        for jj in range(8 - ii):
                            moments[ii, jj] = 0.0
                for u in range(n_u):
                    l0, l1, l2 = urows[u, 0], urows[u, 1], urows[u, 2]
                    inv = 1.0 / (q0 * l0 + q1 * l1 + q2 * l2)
                    ak = (l0 - l2) * inv
                    bk = (l1 - l2) * inv
                    row_a[u] = ak
                    row_b[u] = bk
                    wu = weights[u]
                    full_g0 -= wu * ak
                    full_g1 -= wu * bk
                    full_h00 += wu * ak * ak
                    full_h01 += wu * ak * bk
                    full_h11 += wu * bk * bk
                    if use_taylor:
                        pl2 = urows[u, u2]
                        pak = (urows[u, u0] - pl2) * inv
                        pbk = (urows[u, u1] - pl2) * inv
                        tay_a[u] = pak
                        tay_b[u] = pbk
                        aa = abs(pak)
                        ab = abs(pbk)
                        s_a += wu * aa
                        s_b += wu * ab
                        if aa > a_max:
                            a_max = aa
                        if ab > b_max:
                            b_max = ab
                        pa_v = 1.0
                        for ii in range(8):
                            pb_v = pa_v
                            for jj in range(8 - ii):
                                moments[ii, jj] += wu * pb_v
                                pb_v *= pbk
                            pa_v *= pak
                if use_taylor:
                    if not (np.isfinite(s_a) and np.isfinite(s_b) and np.isfinite(a_max) and np.isfinite(b_max)):
                        use_taylor = False
                    else:
                        for ii in range(8):
                            for jj in range(8 - ii):
                                if not np.isfinite(moments[ii, jj]):
                                    use_taylor = False
                                    break
                            if not use_taylor:
                                break
                last = count - 1
                q_half = 0.5 * prior / (last + 3.0 * prior)
                for u in range(n_u):
                    am = row_a[u]
                    bm = row_b[u]
                    if am == 0.0 and bm == 0.0:
                        up0[u], up2[u] = q0, q2
                        continue
                    if use_taylor:
                        rp0, rp1, rp2, tok = _newton_taylor_loo(
                            moments, binom, pq0, pq1, pq2, tay_a[u], tay_b[u],
                            prior, tolerance, q_half, s_a, s_b, a_max, b_max,
                        )
                        if tok:
                            up0[u] = rp2 if u2 == 0 else rp0
                            up2[u] = rp0 if u0 == 2 else (rp1 if u1 == 2 else rp2)
                            continue
                    g0 = full_g0 + am
                    g1 = full_g1 + bm
                    h00 = full_h00 - am * am
                    h01 = full_h01 - am * bm
                    h11 = full_h11 - bm * bm
                    det = h00 * h11 - h01 * h01
                    w0, w1, w2 = q0, q1, q2
                    if det > 0.0 and np.isfinite(det):
                        s0 = (h01 * g1 - h11 * g0) / det
                        s1 = (h01 * g0 - h00 * g1) / det
                        cand0 = q0 + s0
                        cand1 = q1 + s1
                        cand2 = q2 - s0 - s1
                        if (
                            cand0 >= q_half
                            and cand1 >= q_half
                            and cand2 >= q_half
                            and cand0 > 0.0
                            and cand1 > 0.0
                            and cand2 > 0.0
                        ):
                            tot_c = cand0 + cand1 + cand2
                            w0, w1, w2 = cand0 / tot_c, cand1 / tot_c, cand2 / tot_c
                    weights[u] -= 1.0
                    p0, p1, p2, ok = _newton_weighted(urows, weights, n_u, float(last), prior, tolerance, w0, w1, w2)
                    weights[u] += 1.0
                    if not ok:
                        p0, _, p2, capped = _fit_site(rows, count, u_first[u], prior, iterations, tolerance, q0, q1, q2)
                        if capped:
                            loo_caps += int(weights[u])
                    up0[u], up2[u] = p0, p2
                for n in range(samples):
                    u = sample_u[n]
                    if u < 0:
                        loo[n, site, 0], loo[n, site, 1] = q0, q2
                    else:
                        loo[n, site, 0], loo[n, site, 1] = up0[u], up2[u]
            else:
                # Precompute full-cohort gradient, Hessian, and degree-3 Taylor moments at q* in one lightweight O(count) pass;
                # lazily build degree-4..7 moments only if any sample fails the certified degree-2 remainder bound.
                h22_p = prior / (q2 * q2)
                full_h00 = prior / (q0 * q0) + h22_p
                full_h01 = h22_p
                full_h11 = prior / (q1 * q1) + h22_p
                full_g0 = prior / q2 - prior / q0
                full_g1 = prior / q2 - prior / q1
                use_taylor = count >= 16 and q0 > 0.0 and q1 > 0.0 and q2 > 0.0
                if q0 >= q1 and q0 >= q2:
                    u0, u1, u2 = 2, 1, 0
                    pq0, pq1, pq2 = q2, q1, q0
                elif q1 >= q2:
                    u0, u1, u2 = 0, 2, 1
                    pq0, pq1, pq2 = q0, q2, q1
                else:
                    u0, u1, u2 = 0, 1, 2
                    pq0, pq1, pq2 = q0, q1, q2
                s_a = 0.0
                s_b = 0.0
                a_max = 0.0
                b_max = 0.0
                m10 = m01 = m20 = m11 = m02 = m30 = m21 = m12 = m03 = 0.0
                for k in range(count):
                    l0, l1, l2 = rows[k, 0], rows[k, 1], rows[k, 2]
                    inv = 1.0 / (q0 * l0 + q1 * l1 + q2 * l2)
                    ak = (l0 - l2) * inv
                    bk = (l1 - l2) * inv
                    row_a[k] = ak
                    row_b[k] = bk
                    full_g0 -= ak
                    full_g1 -= bk
                    full_h00 += ak * ak
                    full_h01 += ak * bk
                    full_h11 += bk * bk
                    if use_taylor:
                        pl2 = rows[k, u2]
                        pak = (rows[k, u0] - pl2) * inv
                        pbk = (rows[k, u1] - pl2) * inv
                        tay_a[k] = pak
                        tay_b[k] = pbk
                        aa = abs(pak)
                        ab = abs(pbk)
                        s_a += aa
                        s_b += ab
                        if aa > a_max:
                            a_max = aa
                        if ab > b_max:
                            b_max = ab
                        m10 += pak
                        m01 += pbk
                        aa2 = pak * pak
                        ab2 = pak * pbk
                        bb2 = pbk * pbk
                        m20 += aa2
                        m11 += ab2
                        m02 += bb2
                        m30 += aa2 * pak
                        m21 += aa2 * pbk
                        m12 += pak * bb2
                        m03 += bb2 * pbk
                if use_taylor:
                    if not (
                        np.isfinite(s_a)
                        and np.isfinite(s_b)
                        and np.isfinite(a_max)
                        and np.isfinite(b_max)
                        and np.isfinite(m30 + m21 + m12 + m03)
                    ):
                        use_taylor = False
                ab_bound = a_max if a_max >= b_max else b_max
                have_deg6 = False
                deg6_ok = use_taylor
                last = count - 1
                q_min = prior / (last + 3.0 * prior)
                q_half = 0.5 * q_min
                for n in range(samples):
                    m = index[n]
                    if m < 0:
                        loo[n, site, 0], loo[n, site, 1] = q0, q2
                        continue
                    am = row_a[m]
                    bm = row_b[m]
                    if am == 0.0 and bm == 0.0:
                        loo[n, site, 0], loo[n, site, 1] = q0, q2
                        continue
                    if use_taylor:
                        rp0, rp1, rp2, tok = _newton_taylor_loo_deg2(
                            m10, m01, m20, m11, m02, m30, m21, m12, m03,
                            pq0, pq1, pq2, tay_a[m], tay_b[m],
                            prior, tolerance, q_half, s_a, s_b, ab_bound,
                        )
                        if tok:
                            loo[n, site, 0] = rp2 if u2 == 0 else rp0
                            loo[n, site, 1] = rp0 if u0 == 2 else (rp1 if u1 == 2 else rp2)
                            continue
                        if deg6_ok and not have_deg6:
                            for ii in range(8):
                                for jj in range(8 - ii):
                                    moments[ii, jj] = 0.0
                            for kk in range(count):
                                pak = tay_a[kk]
                                pbk = tay_b[kk]
                                pa_v = 1.0
                                for ii in range(8):
                                    pb_v = pa_v
                                    for jj in range(8 - ii):
                                        moments[ii, jj] += pb_v
                                        pb_v *= pbk
                                    pa_v *= pak
                            for ii in range(8):
                                for jj in range(8 - ii):
                                    if not np.isfinite(moments[ii, jj]):
                                        deg6_ok = False
                                        break
                                if not deg6_ok:
                                    break
                            have_deg6 = True
                        if deg6_ok:
                            rp0, rp1, rp2, tok = _newton_taylor_loo(
                                moments, binom, pq0, pq1, pq2, tay_a[m], tay_b[m],
                                prior, tolerance, q_half, s_a, s_b, a_max, b_max,
                            )
                            if tok:
                                loo[n, site, 0] = rp2 if u2 == 0 else rp0
                                loo[n, site, 1] = rp0 if u0 == 2 else (rp1 if u1 == 2 else rp2)
                                continue
                    g0 = full_g0 + am
                    g1 = full_g1 + bm
                    h00 = full_h00 - am * am
                    h01 = full_h01 - am * bm
                    h11 = full_h11 - bm * bm
                    det = h00 * h11 - h01 * h01
                    w0, w1, w2 = q0, q1, q2
                    if det > 0.0 and np.isfinite(det):
                        s0 = (h01 * g1 - h11 * g0) / det
                        s1 = (h01 * g0 - h00 * g1) / det
                        cand0 = q0 + s0
                        cand1 = q1 + s1
                        cand2 = q2 - s0 - s1
                        if (
                            cand0 >= q_half
                            and cand1 >= q_half
                            and cand2 >= q_half
                            and cand0 > 0.0
                            and cand1 > 0.0
                            and cand2 > 0.0
                        ):
                            tot_c = cand0 + cand1 + cand2
                            w0, w1, w2 = cand0 / tot_c, cand1 / tot_c, cand2 / tot_c
                    # Swap omitted row past scan, polish with exact 2x2 Newton, restore row.
                    for g in range(3):
                        rows[m, g], rows[last, g] = rows[last, g], rows[m, g]
                    p0, p1, p2, ok = _newton_fast(rows, last, prior, tolerance, w0, w1, w2)
                    for g in range(3):
                        rows[m, g], rows[last, g] = rows[last, g], rows[m, g]
                    if not ok:
                        p0, _, p2, capped = _fit_site(rows, count, m, prior, iterations, tolerance, q0, q1, q2)
                        loo_caps += capped
                    loo[n, site, 0], loo[n, site, 1] = p0, p2
            loo_fits += count
    return full_caps, loo_caps, loo_fits


# Per-worker and aggregate float64 GL scratch budgets for _frequencies (AUDIT-03:174).
_FREQ_WORKER_BYTES = 16 << 20
_FREQ_TOTAL_BYTES = 1200 << 20


def _frequency_block_sites(n_samples: int, n_threads: int) -> int:
    """Size a worker's site block so T * 24 * block_sites * N stays <= ~1.2 GiB (with 16 MiB/worker cap)."""
    per_worker = min(_FREQ_WORKER_BYTES, _FREQ_TOTAL_BYTES // max(1, int(n_threads)))
    return max(64, min(4096, per_worker // max(1, 24 * int(n_samples))))


def _frequencies(likelihoods, observed, n_sites, excluded, map_work, loo, diagnostics=None):
    keep = None if excluded is None or not np.any(excluded) else ~np.asarray(excluded, dtype=np.bool_)
    block_sites = _frequency_block_sites(likelihoods.shape[0], live_threads())
    width = (
        min(likelihood_window_sites(likelihoods), block_sites)
        if not isinstance(likelihoods, np.ndarray)
        else block_sites
    )
    windows = [(start, min(n_sites, start + width)) for start in range(0, n_sites, width)]
    full = np.empty((n_sites, 3), dtype=np.float64)

    def window(bounds):
        start, stop = bounds
        columns = np.arange(start, stop)
        gl = np.ascontiguousarray(gather_likelihoods(likelihoods, columns), dtype=np.float64)
        seen = np.ascontiguousarray(gather_observed(observed, columns), dtype=np.bool_)
        if keep is not None:
            seen = np.ascontiguousarray(seen & keep[:, None])
        return _fit_window(
            gl, seen, COHORT_PRIOR, COHORT_MAX_ITERATIONS, COHORT_TOLERANCE,
            full[start:stop], None if loo is None else loo[:, start:stop],
        )

    # Workers have disjoint windows and write directly into the contig output.
    full_caps, loo_caps, loo_fits = 0, 0, 0
    for full_count, loo_count, fits in map_work(window, windows):
        full_caps += full_count
        loo_caps += loo_count
        loo_fits += fits
    if diagnostics is not None:
        diagnostics.update(full_fits=n_sites, loo_fits=loo_fits, full_em_capped=full_caps, loo_em_capped=loo_caps)
    return full


def leave_one_out_frequencies(
    likelihoods, observed, n_sites: int, *, excluded=None, map_work=map, full_cohort: bool = False,
    diagnostics: dict | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Exact evidence leave-one-out laws float32[N, L, 2], storing dosages 0 and 2."""
    loo = np.empty((likelihoods.shape[0], n_sites, 2), dtype=np.float32)
    full = _frequencies(likelihoods, observed, n_sites, excluded, map_work, loo, diagnostics)
    return (full, loo) if full_cohort else loo


def dosage_frequencies(homozygotes: np.ndarray) -> np.ndarray:
    """Expand the two stored homozygote probabilities in float64 at a bounded window."""
    p0, p2 = np.moveaxis(np.asarray(homozygotes, dtype=np.float64), -1, 0)
    return np.stack((p0, np.maximum(0.0, 1.0 - (p0 + p2)), p2), axis=-1)


def dosage_window(source, left: int, right: int) -> np.ndarray:
    """Borrow or compute a sample's three dosage columns over one window."""
    if source is None:
        return np.full((right - left, 3), 1.0 / 3.0)
    if callable(source):
        return source(left, right)
    return np.ascontiguousarray(source[left:right])


def gather_laws(source, columns, samples=slice(None)):
    """Read compact dosage laws in the caller's sample and marker order. A C-contiguous float32 or float64 array
    [N, L, D] is gathered at integer marker indices in parallel on the calling thread's Numba team (_gather_into, the
    same values)."""
    if isinstance(source, np.ndarray):
        rows = _row_index(source, samples)
        index = np.asarray(columns)
        if (rows is not None and source.ndim == 3 and index.ndim == 1 and np.issubdtype(index.dtype, np.integer)
                and (not len(index) or 0 <= index.min() <= index.max() < source.shape[1])):
            out = np.empty((len(rows), len(index), source.shape[2]), dtype=source.dtype)
            with bounded_team(len(rows) * -(-len(index) // LEAVE_ONE_OUT_BLOCK)):
                _gather_into(source, rows, np.require(index, dtype=np.int64, requirements=("C", "W")), out)
            return out
        if isinstance(samples, slice):
            return source[samples, columns]
        s_arr = np.asarray(samples)
        if s_arr.ndim == 1 and isinstance(columns, slice):
            return source[samples, columns]
        if source.ndim >= 2 and s_arr.ndim == 1 and index.ndim == 1:
            n_rows = int(np.count_nonzero(s_arr)) if s_arr.dtype == np.bool_ else s_arr.size
            n_cols = int(np.count_nonzero(index)) if index.dtype == np.bool_ else index.size
            if source.shape[0] * n_cols < n_rows * source.shape[1]:
                return source[:, columns][samples]
        return source[samples][:, columns]
    return source.gather(samples, columns)


def _row_index(source: np.ndarray, samples) -> np.ndarray | None:
    """int64 row indices of ``samples`` (a slice or a non-negative integer array) into a C-contiguous float32 or
    float64 array ``source``, or None where the parallel gathers do not apply."""
    if not (source.dtype in (np.float32, np.float64) and source.flags.c_contiguous):
        return None
    if isinstance(samples, slice):
        return np.arange(len(source), dtype=np.int64)[samples]
    index = np.asarray(samples)
    if index.ndim == 1 and np.issubdtype(index.dtype, np.integer) and (
            not len(index) or 0 <= index.min() <= index.max() < len(source)):
        return np.require(index, dtype=np.int64, requirements=("C", "W"))
    return None  # NumPy indexing then wraps or refuses the out-of-range indices as before


@kernel(
    overloads=(
        "f32[3]:?, i64[1]:?, i64[1], f32[3]",
        "f64[3]:?, i64[1]:?, i64[1], f64[3]",
    ),
    cache=True, parallel=True, nogil=True,
)
def _gather_into(source, rows, columns, out):
    """out[i, j] = source[rows[i], columns[j]] in parallel over rows and column blocks."""
    n, m, depth = out.shape
    blocks = (m + LEAVE_ONE_OUT_BLOCK - 1) // LEAVE_ONE_OUT_BLOCK
    for task in prange(n * blocks):
        i, block = task // blocks, task % blocks
        r = rows[i]
        for j in range(block * LEAVE_ONE_OUT_BLOCK, min(m, (block + 1) * LEAVE_ONE_OUT_BLOCK)):
            c = columns[j]
            for k in range(depth):
                out[i, j, k] = source[r, c, k]


@dataclass(frozen=True)
class CohortColumns:
    """Borrow a cohort and expose a local marker axis without copying its laws."""

    source: object
    columns: np.ndarray

    def gather(self, samples, columns):
        return gather_laws(self.source, self.columns[columns], samples)


@dataclass(frozen=True)
class GenotypePredictions:
    sites: np.ndarray
    own: np.ndarray
    sums: np.ndarray


@dataclass(frozen=True)
class PaintingCohort:
    """Painting leave-one-out with the exact evidence law on uncovered markers."""

    evidence: np.ndarray
    predictions: tuple[GenotypePredictions, ...]
    _order: np.ndarray = field(init=False, repr=False, compare=False)
    _starts: np.ndarray = field(init=False, repr=False, compare=False)
    _ends: np.ndarray = field(init=False, repr=False, compare=False)
    _prefix_max_end: np.ndarray = field(init=False, repr=False, compare=False)
    _disjoint: bool = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        spans = [
            (int(piece.sites[0]), int(piece.sites[-1]), idx)
            for idx, piece in enumerate(self.predictions)
            if len(piece.sites) > 0 and len(piece.own) > 1
        ]
        spans.sort()
        if spans:
            starts = np.asarray([s for s, _, _ in spans], dtype=np.int64)
            ends = np.asarray([e for _, e, _ in spans], dtype=np.int64)
            order = np.asarray([i for _, _, i in spans], dtype=np.int64)
            prefix_max = np.maximum.accumulate(ends)
            disjoint = bool(len(spans) <= 1 or np.all(starts[1:] > prefix_max[:-1]))
        else:
            starts = ends = order = prefix_max = np.zeros(0, dtype=np.int64)
            disjoint = True
        object.__setattr__(self, "_order", order)
        object.__setattr__(self, "_starts", starts)
        object.__setattr__(self, "_ends", ends)
        object.__setattr__(self, "_prefix_max_end", prefix_max)
        object.__setattr__(self, "_disjoint", disjoint)

    def gather(self, samples, columns):
        cols = _column_indices(columns, self.evidence.shape[1])
        if len(cols) == 0 or len(self._order) == 0:
            return np.asarray(gather_laws(self.evidence, cols, samples), dtype=np.float64)
        c_min = int(cols.min())
        c_max = int(cols.max())
        hi_p = int(np.searchsorted(self._starts, c_max, side="right"))
        lo_p = int(np.searchsorted(self._prefix_max_end[:hi_p], c_min, side="left"))
        if lo_p >= hi_p:
            return np.asarray(gather_laws(self.evidence, cols, samples), dtype=np.float64)
        if self._disjoint and hi_p - lo_p > 1:
            p = np.searchsorted(self._starts[lo_p:hi_p], cols, side="right") - 1
            cand = np.flatnonzero(p >= 0)
            if len(cand):
                p_cand = p[cand] + lo_p
                in_span = cols[cand] <= self._ends[p_cand]
                cand = cand[in_span]
                p_cand = p_cand[in_span]
            if not len(cand):
                return np.asarray(gather_laws(self.evidence, cols, samples), dtype=np.float64)
            sort_idx = np.argsort(p_cand, kind="mergesort")
            cand_s = cand[sort_idx]
            p_s = p_cand[sort_idx]
            cuts = np.r_[0, np.flatnonzero(p_s[1:] != p_s[:-1]) + 1, len(p_s)]
            result = None
            single_full = len(cand) == len(cols) and len(cuts) == 2
            for r0, r1 in zip(cuts[:-1].tolist(), cuts[1:].tolist(), strict=True):
                piece = self.predictions[int(self._order[p_s[r0]])]
                sub_pos = cand_s[r0:r1]
                sub_cols = cols[sub_pos]
                index = np.searchsorted(piece.sites, sub_cols)
                hit = index < len(piece.sites)
                hit[hit] = piece.sites[index[hit]] == sub_cols[hit]
                if not np.any(hit):
                    continue
                predicted = _leave_one_out_rows(piece.own, piece.sums, samples, index[hit])
                if single_full and np.all(hit):
                    return np.asarray(predicted, dtype=np.float64)
                if result is None:
                    result = np.array(gather_laws(self.evidence, cols, samples), dtype=np.float64, copy=True)
                result[:, sub_pos[hit]] = predicted
            if result is None:
                return np.asarray(gather_laws(self.evidence, cols, samples), dtype=np.float64)
            return result
        if hi_p - lo_p == 1:
            candidates = (int(self._order[lo_p]),)
        else:
            candidates = tuple(sorted(int(self._order[k]) for k in range(lo_p, hi_p) if self._ends[k] >= c_min))
        result = None
        if len(candidates) > 1:
            if len(cols) > 1 and bool(np.any(cols[1:] < cols[:-1])):
                order = np.argsort(cols, kind="mergesort")
                cols_s = cols[order]
            else:
                order = None
                cols_s = cols
            n_cols = len(cols_s)
            for idx in candidates:
                piece = self.predictions[idx]
                q0 = int(np.searchsorted(cols_s, piece.sites[0], side="left"))
                q1 = int(np.searchsorted(cols_s, piece.sites[-1], side="right"))
                if q0 >= q1:
                    continue
                sub_cols = cols_s[q0:q1]
                index = np.searchsorted(piece.sites, sub_cols)
                found = index < len(piece.sites)
                found[found] = piece.sites[index[found]] == sub_cols[found]
                if not np.any(found):
                    continue
                predicted = _leave_one_out_rows(piece.own, piece.sums, samples, index[found])
                if idx == candidates[-1] and q0 == 0 and q1 == n_cols and np.all(found):
                    if order is None:
                        return np.asarray(predicted, dtype=np.float64)
                    out = np.empty_like(predicted, dtype=np.float64)
                    out[:, order] = predicted
                    return out
                if result is None:
                    result = np.array(gather_laws(self.evidence, cols, samples), dtype=np.float64, copy=True)
                hit_pos = (q0 + np.flatnonzero(found)) if order is None else order[q0:q1][found]
                result[:, hit_pos] = predicted
            if result is None:
                return np.asarray(gather_laws(self.evidence, cols, samples), dtype=np.float64)
            return result
        for idx in candidates:
            piece = self.predictions[idx]
            index = np.searchsorted(piece.sites, cols)
            found = index < len(piece.sites)
            found[found] = piece.sites[index[found]] == cols[found]
            if not np.any(found):
                continue
            predicted = _leave_one_out_rows(piece.own, piece.sums, samples, index[found])
            if np.all(found):
                return np.asarray(predicted, dtype=np.float64)
            if result is None:
                result = np.array(gather_laws(self.evidence, cols, samples), dtype=np.float64, copy=True)
            result[:, found] = predicted
        if result is None:
            return np.asarray(gather_laws(self.evidence, cols, samples), dtype=np.float64)
        return result


def painting_cohort(painting, evidence_positions, evidence_laws):
    """Use the finished painting's predictions, including those of libraries without reads."""
    pieces = tuple(
        GenotypePredictions(
            np.searchsorted(evidence_positions, component.states.positions), component.genotype_laws,
            component.genotype_laws.sum(axis=0, dtype=np.float64),
        )
        for component in painting.components if component.genotype_laws is not None
    )
    return PaintingCohort(evidence_laws, pieces)


def painting_leave_one_out(own: np.ndarray, total: np.ndarray, samples: int) -> np.ndarray:
    """Use the sum of predicted dosage laws at each site to exclude the scored library."""
    if samples <= 1:
        shape = np.broadcast_shapes(np.shape(own), np.shape(total))
        if shape and shape[-1] == 2:
            return np.full(shape, UNIFORM_HOMOZYGOTE, dtype=np.float64)
        return np.full(shape, 1.0 / max(shape[-1], 1) if shape else UNIFORM_HOMOZYGOTE, dtype=np.float64)
    return (total - own) / (samples - 1)


# Columns per work item of the parallel leave-one-out gather (dimension-only scheduling: no effect on any value).
LEAVE_ONE_OUT_BLOCK = 4096


@kernel(
    overloads="f32[3]:?|f64[3]|f64[3]:ro, f64[2]:?, i64[1], i64[1], f64, f64[3]",
    cache=True, parallel=True, nogil=True,
)
def _leave_one_out_into(own, sums, rows, columns, divisor, out):
    """out[i, j] = (sums[columns[j]] - own[rows[i], columns[j]]) / divisor in float64, in parallel over rows and column
    blocks: painting_leave_one_out of gather_laws(own, columns, rows), the same operations per value."""
    n, m, depth = out.shape
    blocks = (m + LEAVE_ONE_OUT_BLOCK - 1) // LEAVE_ONE_OUT_BLOCK
    for task in prange(n * blocks):
        i, block = task // blocks, task % blocks
        r = rows[i]
        for j in range(block * LEAVE_ONE_OUT_BLOCK, min(m, (block + 1) * LEAVE_ONE_OUT_BLOCK)):
            c = columns[j]
            for k in range(depth):
                out[i, j, k] = (sums[c, k] - np.float64(own[r, c, k])) / divisor


def _leave_one_out_rows(own, sums, samples, columns: np.ndarray) -> np.ndarray:
    """painting_leave_one_out(gather_laws(own, columns, samples), sums[columns], len(own)): one parallel gather on the
    calling thread's Numba team (_leave_one_out_into, the same values) for C-contiguous float32 or float64 laws own
    [N, L, D] and float64 sums [L, D] at a slice or integer index array of samples; any other input takes the NumPy
    steps."""
    rows = None
    if (isinstance(own, np.ndarray) and own.ndim == 3 and isinstance(sums, np.ndarray) and sums.ndim == 2
            and sums.dtype == np.float64 and sums.flags.c_contiguous and sums.shape == own.shape[1:] and len(own) > 1):
        rows = _row_index(own, samples)
    if rows is None:
        return painting_leave_one_out(gather_laws(own, columns, samples), sums[columns], len(own))
    columns = np.require(columns, dtype=np.int64, requirements=("C", "W"))
    if len(columns) and not 0 <= columns.min() <= columns.max() < own.shape[1]:
        return painting_leave_one_out(gather_laws(own, columns, samples), sums[columns], len(own))
    out = np.empty((len(rows), len(columns), own.shape[2]))
    with bounded_team(len(rows) * -(-len(columns) // LEAVE_ONE_OUT_BLOCK)):
        _leave_one_out_into(own, sums, rows, columns, float(len(own) - 1), out)
    return out
