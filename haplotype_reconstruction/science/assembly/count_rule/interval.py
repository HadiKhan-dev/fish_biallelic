"""Bayesian bootstrap of the two margins of one founder comparison.

With independent unit-rate exponentials E, the shared sample weights are S E / sum(E).
To compare the two margins to x, subtract each charge and x divided by S from the
corresponding coefficients. Both margins exceed x iff both resulting dot products
with E are positive. The univariate test is an exponential race. The bivariate test
uses the same race to compute a characteristic function, followed by numerical inversion.

Owns: uncertainty intervals and bounds on their lower endpoints. No random draws.
Method: docs/methods/assembly.md#aj31.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from ....core.kernels import kernel


@kernel(overloads="f64[1], f64", cache=True, nogil=True, error_model="numpy")
def _marginal_cdf(values, x):
    """P(sum((values - x) * E) <= 0). The recurrence depends on the previous row and column."""
    pos = values[values > x] - x
    neg = x - values[values < x]
    if len(pos) == 0:
        return 1.0
    if len(neg) == 0:
        return 0.0
    # If p E_i runs out before q E_j (probability q/(p+q)), the remaining
    # negative contribution is again q Exp(1). Otherwise remove j.
    row = np.ones(len(neg) + 1)
    for p in pos:
        row[0] = 0.0
        for j in range(len(neg)):
            q = neg[j]
            row[j + 1] = (q * row[j + 1] + p * row[j]) / (p + q)
    return row[-1]


def analytic_dirichlet_cdf(values, rhs):
    """CDF of a single weighted sum, including atoms at constant contributions."""
    arr = np.ascontiguousarray(values, dtype=np.float64).reshape(-1)
    if not len(arr):
        return float(rhs >= 0.0)
    if not np.all(np.isfinite(arr)) or not math.isfinite(rhs):
        return math.nan
    return float(_marginal_cdf(arr, float(rhs) / len(arr)))


@kernel(overloads="f64[1]*6", cache=True, nogil=True, error_model="numpy")
def _minimum_transform(p, u, q, v, equal, frequencies):
    """Characteristic function of min(A.E, B.E) at a vector of frequencies.

    On positive differences A-B=p let u=B. On negative differences B-A=q let v=A.
    Race p_i E_i against q_j E_j. Subtracting the first finish from both clocks
    contributes the same amount to BOTH margins, an independent exponential with
    mean (q_j (u_i+p_i) + p_i v_j)/(p_i+q_j). Multiply its transform 1/(1-it mean)
    by the mixture of the two residual transforms. Once a side is empty the minimum
    is a single linear form. Equal coefficients add to both margins independently.

    Each cell depends on the row above and the column to the left. Traverse the
    independent quadrature nodes together in the inner loop (``error_model='numpy'``
    enables full SIMD vectorisation across ``frequencies`` since ``1 + t^2 >= 1``
    and ``p_i + q_j > 0``). O(S²) work, O(S) scratch for a fixed quadrature order.
    """
    width = len(frequencies)
    nq = len(q)
    np_ = len(p)
    real = np.empty((nq + 1, width))
    imag = np.empty((nq + 1, width))
    for k in range(width):
        real[0, k] = 1.0
        imag[0, k] = 0.0
    for j in range(nq):
        vj = v[j]
        for k in range(width):
            t = vj * frequencies[k]
            inv = 1.0 / (1.0 + t * t)
            r0 = real[j, k]
            i0 = imag[j, k]
            real[j + 1, k] = (r0 - t * i0) * inv
            imag[j + 1, k] = (i0 + t * r0) * inv
    for i in range(np_):
        pi = p[i]
        ui = u[i]
        upi = ui + pi
        for k in range(width):
            t = ui * frequencies[k]
            inv = 1.0 / (1.0 + t * t)
            re = real[0, k]
            im = imag[0, k]
            real[0, k] = (re - t * im) * inv
            imag[0, k] = (im + t * re) * inv
        for j in range(nq):
            qj = q[j]
            inv_d = 1.0 / (pi + qj)
            left = pi * inv_d
            above = qj * inv_d
            mean = above * upi + left * v[j]
            for k in range(width):
                t = mean * frequencies[k]
                re = above * real[j + 1, k] + left * real[j, k]
                im = above * imag[j + 1, k] + left * imag[j, k]
                inv = 1.0 / (1.0 + t * t)
                real[j + 1, k] = (re - t * im) * inv
                imag[j + 1, k] = (im + t * re) * inv
    for k in range(width):
        re, im = real[nq, k], imag[nq, k]
        fk = frequencies[k]
        for idx in range(len(equal)):
            t = equal[idx] * fk
            inv = 1.0 / (1.0 + t * t)
            re, im = (re - t * im) * inv, (im + t * re) * inv
        real[nq, k], imag[nq, k] = re, im
    return real[nq], imag[nq]


@lru_cache(maxsize=1)
def _quadrature():
    nodes, weights = np.polynomial.legendre.leggauss(32)
    return (nodes + 1.0) * 0.5, weights * 0.5


@lru_cache(maxsize=1)
def _quadrature_tail():
    nodes, weights = np.polynomial.legendre.leggauss(16)
    return (nodes + 1.0) * 0.5, weights * 0.5


def _minimum_cdf(a, b, x, *, fa=None, fb=None):
    """CDF for the smaller weighted average. Normalize each half-space without changing its sign."""
    if a.max() <= x or b.max() <= x:
        return 1.0
    if a.min() >= x:
        return float(_marginal_cdf(b, x)) if fb is None else float(fb)
    if b.min() >= x:
        return float(_marginal_cdf(a, x)) if fa is None else float(fa)
    # The union of the two failure events is bounded by its marginals.
    # If they already determine the result at integration precision, avoid
    # inverting the oscillatory transform in a remote tail.
    if fa is None:
        fa = float(_marginal_cdf(a, x))
    if fb is None:
        fb = float(_marginal_cdf(b, x))
    lower, upper = max(fa, fb), min(1.0, fa + fb)
    if upper - lower <= 1e-14:
        return lower
    first, second = a - x, b - x
    first /= np.linalg.norm(first)
    second /= np.linalg.norm(second)
    diff = first - second
    pos, neg = diff > 0.0, diff < 0.0
    p, q = diff[pos], -diff[neg]
    u, v, equal = second[pos], first[neg], first[diff == 0.0]
    if not len(p) or not len(q):
        return fa if not len(p) else fb
    # Gil-Pelaez midpoint rule when the characteristic function is analytic in a wide strip
    # |Im(t)| < R = 1 / max(|first|, |second|). By Bernstein/Cramer's bound I(D) >= (D^2/2)/(1 + D/R),
    # solving (D^2/2)/(1 + D/R) = 37 gives D = 37/R + sqrt((37/R)^2 + 74), suppressing Poisson-summation
    # aliasing below exp(-37) < 1e-16 across all R >= 2.
    m_max = max(float(np.abs(first).max()), float(np.abs(second).max()))
    strip_r = 1.0 / m_max if m_max > 0.0 else 1.0
    mu = max(abs(float(first.sum())), abs(float(second.sum())))
    inv_r = 37.0 / strip_r
    tail_d = inv_r + math.sqrt(inv_r * inv_r + 74.0)
    spacing = 2.0 * math.pi / (mu + tail_d)
    if strip_r >= 2.0 and spacing >= 0.25:
        m0 = max(12, min(28, int(math.ceil(10.5 / spacing))))
        t = (np.arange(m0, dtype=np.float64) + 0.5) * spacing
        re, im = _minimum_transform(p, u, q, v, equal, t)
        integral = float(np.sum(im / t)) * spacing
        if max(float(np.max(np.abs(re[-3:]))), float(np.max(np.abs(im[-3:])))) <= 1e-13:
            return min(upper, max(lower, 0.5 - integral / math.pi))
        t_end = m0 * spacing
        for _ in range(12):
            t_next = t_end + (np.arange(16, dtype=np.float64) + 0.5) * spacing
            re, im = _minimum_transform(p, u, q, v, equal, t_next)
            integral += float(np.sum(im / t_next)) * spacing
            t_end += 16.0 * spacing
            if max(float(np.max(np.abs(re[-3:]))), float(np.max(np.abs(im[-3:])))) <= 1e-13:
                return min(upper, max(lower, 0.5 - integral / math.pi))
        nodes_t, weights_t = _quadrature_tail()
        start, stop = t_end, max(4.0 * t_end, t_end + 8.0)
        for _ in range(32):
            t_g = start + (stop - start) * nodes_t
            re, im = _minimum_transform(p, u, q, v, equal, t_g)
            integral += float(np.dot(weights_t, im / t_g)) * (stop - start)
            if max(abs(re[-1]), abs(im[-1])) <= 1e-13:
                break
            start, stop = stop, 4.0 * stop
        return min(upper, max(lower, 0.5 - integral / math.pi))
    # Small-strip regime (few samples or single dominant carrier): geometric Gauss-Legendre panels.
    nodes, weights = _quadrature()
    start = 0.0
    stop = 4.0 / max(1.0, abs(first.sum()) / 3.0, abs(second.sum()) / 3.0)
    integral = 0.0
    for _ in range(40):
        t = start + (stop - start) * nodes
        re, im = _minimum_transform(p, u, q, v, equal, t)
        integral += float(np.dot(weights, im / t)) * (stop - start)
        if max(abs(re[-1]), abs(im[-1])) <= 1e-13:
            break
        start, stop = stop, 4.0 * stop
    return min(upper, max(lower, 0.5 - integral / math.pi))


def _quantile(cdf, lo, hi, prob):
    if lo >= hi:
        return lo
    from scipy.optimize import brentq

    return float(brentq(lambda x: cdf(x) - prob, lo, hi, xtol=1e-13, rtol=1e-13, maxiter=128))


def _solve_joint_quantile(a, b, lo_fn, hi, prob, f_hi, qa_hi, qb_hi):
    """Safeguarded log-tail secant/Illinois solver starting from ``hi`` using the dominant marginal slope.

    Evaluates ``lo_fn()`` (the two ``p/2`` marginal quantiles) lazily only if the first secant
    steps from ``hi`` do not immediately bracket the root below ``prob``."""
    dom = a if qa_hi <= qb_hi else b
    hard_lo = float(min(a[0], b[0]))
    if hard_lo >= hi:
        return float(hi)
    span = max(hi - hard_lo, 1e-12)
    dx = min(span * 1e-3, max(1e-7 * (1.0 + abs(hi)), 1e-9))
    f_dom_hi = float(_marginal_cdf(dom, hi))
    f_dom_dn = float(_marginal_cdf(dom, hi - dx))
    slope = (f_dom_hi - f_dom_dn) / dx
    use_log = prob < 0.25 or prob > 0.75

    def gval(f):
        if not use_log:
            return f - prob
        if prob < 0.25:
            return math.log(max(f, 1e-300)) - math.log(prob)
        return math.log(1.0 - prob) - math.log(max(1.0 - f, 1e-300))

    x_hi, g_hi = float(hi), gval(f_hi)
    x_lo = hard_lo
    g_lo = None
    lo_resolved = False

    def ensure_lo():
        nonlocal x_lo, lo_resolved
        if not lo_resolved:
            lo_resolved = True
            cand_lo = float(lo_fn())
            if cand_lo > x_lo and cand_lo < x_hi:
                x_lo = cand_lo

    if slope > 1e-15:
        if use_log:
            scale = max(f_dom_hi, prob) if prob < 0.25 else max(1.0 - f_dom_hi, 1.0 - prob)
            d_step = g_hi * scale / slope
        else:
            d_step = (f_hi - prob) / slope
        x_cur = x_hi - d_step
        if not (x_lo < x_cur < x_hi):
            ensure_lo()
            x_cur = 0.5 * (x_lo + x_hi)
    else:
        ensure_lo()
        x_cur = 0.5 * (x_lo + x_hi)

    px, pg = x_hi, g_hi
    stall = 0
    for _ in range(48):
        f_cur = _minimum_cdf(a, b, x_cur)
        g_cur = gval(f_cur)
        tol_x = 1e-13 * (1.0 + abs(x_cur))
        if f_cur == prob or (g_lo is not None and (x_hi - x_lo) <= tol_x):
            return float(x_cur)
        if g_cur > 0.0:
            x_hi, g_hi = x_cur, g_cur
        else:
            x_lo, g_lo = x_cur, g_cur
        if g_lo is not None and (x_hi - x_lo) <= tol_x:
            return float(0.5 * (x_lo + x_hi))
        if abs(g_cur - pg) > 1e-15:
            x_next = x_cur - g_cur * (x_cur - px) / (g_cur - pg)
        else:
            ensure_lo()
            x_next = 0.5 * (x_lo + x_hi)
        if g_lo is None:
            if not (x_lo < x_next < x_hi):
                ensure_lo()
                x_next = 0.5 * (x_lo + x_hi)
        else:
            eps_b = 1e-14 * (x_hi - x_lo)
            if not (x_lo + eps_b < x_next < x_hi - eps_b) or stall >= 3:
                if abs(g_hi - g_lo) > 1e-15 and stall < 3:
                    x_next = x_lo - g_lo * (x_hi - x_lo) / (g_hi - g_lo)
                    if not (x_lo + eps_b < x_next < x_hi - eps_b):
                        x_next = 0.5 * (x_lo + x_hi)
                else:
                    x_next = 0.5 * (x_lo + x_hi)
                stall = 0
            else:
                stall = stall + 1 if abs(x_next - x_cur) > 0.5 * abs(x_cur - px) else 0
        px, pg = x_cur, g_cur
        x_cur = x_next
    if g_lo is None:
        ensure_lo()
    if _minimum_cdf(a, b, x_lo) >= prob - 1e-13:
        return float(x_lo)
    if _minimum_cdf(a, b, x_hi) <= prob:
        return float(x_hi)
    return _quantile(lambda x: _minimum_cdf(a, b, x), x_lo, x_hi, prob)


def _marginal_quantile(values, prob):
    return _quantile(lambda x: _marginal_cdf(values, x), float(values.min()), float(values.max()), prob)


def analytic_dirichlet_quantile(values, prob, *, offset=0.0):
    arr = np.sort(np.asarray(values, np.float64).reshape(-1))
    if not len(arr) or not np.all(np.isfinite(arr)):
        return float(arr.sum() - offset)
    return len(arr) * _marginal_quantile(arr, prob) - offset


def analytic_dirichlet_interval(values, *, offset=0.0, level=0.95):
    tail = 0.5 * (1.0 - level)
    return tuple(analytic_dirichlet_quantile(values, p, offset=offset) for p in (tail, 1.0 - tail))


def joint_interval(total, sequence, *, start, threshold, level, a_quantiles=None, lower_floor_x=None):
    """Central percentile interval of the minimum. The start cost is per sample on total only.

    ``a_quantiles``: optional precomputed ``(qa_tail, qa_hi)`` for ``total - start`` reused
    across a ``ShadowDecisionFamily`` (exact).
    ``lower_floor_x``: optional per-sample floor (from ``omission_ceiling``) below which the
    caller clamps the lower endpoint anyway; skips lower root-finding when ``F(lower_floor_x) <= tail``.
    """
    n = len(total)
    a = np.asarray(total, np.float64) - start
    b = np.asarray(sequence, np.float64)
    if not n or not (np.isfinite(a).all() and np.isfinite(b).all()):
        point = float(min(a.sum(), b.sum()) - threshold)
        return point, point
    # Ordering affects only roundoff. The same permutation applies to both columns.
    if np.all(a <= b) or np.all(b <= a):
        return analytic_dirichlet_interval(np.minimum(a, b), offset=threshold, level=level)
    order = np.lexsort((b, a))
    a, b = a[order], b[order]
    tail = 0.5 * (1.0 - level)
    qa_lo, qa_hi = (a_quantiles[0], a_quantiles[1]) if a_quantiles is not None else (None, None)

    def endpoint(p, qa_p, floor_x=None):
        # The smaller marginal quantile is an upper bracket. With a constant
        # margin it is exact (the other distribution is capped at that atom).
        qa = _marginal_quantile(a, p) if qa_p is None else qa_p
        qb = _marginal_quantile(b, p)
        upper = min(qa, qb)
        if np.ptp(a) == 0.0 or np.ptp(b) == 0.0:
            return upper
        # Short-circuit when the omission guard already lies at or below the joint quantile:
        # F(floor_x) <= p => quantile >= floor_x => min(quantile, floor_x) == floor_x.
        # Conversely, if floor_x < upper and F(floor_x) > p, then quantile < floor_x, so
        # floor_x strictly tightens the upper bracket (never the lower bracket).
        fu = None
        if floor_x is not None and floor_x < upper:
            fa_f = float(_marginal_cdf(a, floor_x))
            fb_f = float(_marginal_cdf(b, floor_x))
            if fa_f + fb_f <= p:
                return floor_x
            f_floor = _minimum_cdf(a, b, floor_x, fa=fa_f, fb=fb_f)
            if f_floor <= p:
                return floor_x
            upper = float(floor_x)
            fu = f_floor
        if fu is None:
            fa_u = float(_marginal_cdf(a, upper))
            fb_u = float(_marginal_cdf(b, upper))
            if fa_u + fb_u <= p + 1e-12:
                return upper
            fu = _minimum_cdf(a, b, upper, fa=fa_u, fb=fb_u)
            if fu <= p + 1e-12:
                return upper
        # Compute the p/2 lower bracket lazily only if secant from upper fails to bracket.
        return _solve_joint_quantile(
            a,
            b,
            lambda: min(_marginal_quantile(a, 0.5 * p), _marginal_quantile(b, 0.5 * p)),
            upper,
            p,
            fu,
            qa,
            qb,
        )

    lo_x = endpoint(tail, qa_lo, floor_x=lower_floor_x)
    hi_x = endpoint(1.0 - tail, qa_hi)
    return n * lo_x - threshold, n * hi_x - threshold


def _retained_samples(n, level):
    """Smallest k with (k/n)**n >= lower-tail mass, from ordinary resampling with replacement."""
    tail = 0.5 * (1.0 - level)
    return max(1, min(n, math.ceil(n * math.exp(math.log(tail) / n))))


def omission_ceiling(values, offset, level):
    """Upper bound on the ordinary bootstrap lower percentile of a single margin.

    With probability (k/S)**S all S draws lie in the k least supporting samples.
    Even S copies of the largest contribution in that subset then bound the margin
    from above. This preserves the possibility of missing concentrated support
    altogether, which continuous Dirichlet weights alone cannot represent.
    """
    n = len(values)
    k = _retained_samples(n, level)
    return float(n * np.partition(values, k - 1)[k - 1] - offset)


def count_band(total, sequence, *, start, threshold, level, a_quantiles=None, om_total=None):
    """Joint Bayesian interval widened downwards for evidence vulnerable to complete carrier omission."""
    n = len(total)
    om_floor = None
    lower_floor_x = None
    if n > 1:
        om_t = (
            omission_ceiling(total, threshold + start * n, level)
            if om_total is None
            else float(om_total)
        )
        om_s = omission_ceiling(sequence, threshold, level)
        om_floor = min(om_t, om_s)
        if math.isfinite(om_floor):
            lower_floor_x = (om_floor + threshold) / n
    lower, upper = joint_interval(
        total,
        sequence,
        start=start,
        threshold=threshold,
        level=level,
        a_quantiles=a_quantiles,
        lower_floor_x=lower_floor_x,
    )
    if om_floor is not None:
        lower = min(lower, om_floor)
    return lower, upper


def _chernoff_bound(low, high, whole, log_tail):
    """Lower bound for the weighted average of any u in [low,high] with sum(u) >= whole.

    Put d = min(low). At fixed t > 0, concave log(1+t*(u-d)) dominates the
    chord between each pair of endpoints. Minimize the sum of these chords by
    filling from the lowest slope up. For the resulting lower bound G(t),
    Markov's inequality on independent exponentials gives

        log P(sum E_i (u_i - c) <= 0) <= S log(1+t*(c-d)) - G(t)

    using the tilt t/(1+t*(c-d)). Solve for c directly. Every trial is a valid
    lower bound. Search quality only affects how often we need a full refit.
    """
    n = len(low)
    d = float(np.min(low))
    a_l = low - d
    a_h = high - d
    size = float(a_h.max())
    if size <= 0.0:
        return d
    need = max(0.0, whole - float(np.sum(low)))
    span = high - low
    pos = span > 0
    span_pos = span[pos]
    a_l_pos = a_l[pos]

    def lower(log_t):
        t = math.exp(log_t) / size
        g = float(np.log1p(t * a_l).sum())
        if need > 0 and span_pos.size:
            # Evaluate the chord increment without subtracting nearly equal logs.
            gain = np.log1p(t * span_pos / (1.0 + t * a_l_pos))
            slopes = gain / span_pos
            order = np.argsort(slopes, kind="stable")
            widths = span_pos[order]
            filled = np.minimum(widths, np.maximum(0.0, need - (np.cumsum(widths) - widths)))
            g += float(np.dot(filled, slopes[order]))
        return d + math.expm1((g + log_tail) / n) / t

    # The range is relative to the largest coefficient. The endpoints and
    # iteration count affect power only. Each next probe needs the previous pair.
    lo, hi = -24.0, 36.0
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    x1, x2 = hi - phi * (hi - lo), lo + phi * (hi - lo)
    f1, f2 = lower(x1), lower(x2)
    for _ in range(32):
        if f1 < f2:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + phi * (hi - lo)
            f2 = lower(x2)
        else:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - phi * (hi - lo)
            f1 = lower(x1)
    return max(d, f1, f2)


def chernoff_polytope_lower_bound(
    low: np.ndarray,
    high: np.ndarray,
    whole: float,
    *,
    offset: float = 0.0,
    level: float = 0.95,
    tolerance: float | None = None,
) -> float | None:
    """Certified lower bound on ``inf_{u in P} Q_tail(sum_s w_s u_s - offset)`` over ``P = {low <= u <= high, sum u >= whole}``.

    Combines the exact corner quantile ``Q_tail(low)`` with the convex-envelope Chernoff polytope bound
    over ``P`` so ``deletion_bound_excludes`` and ``_coupled_deletion_bound_excludes`` certify count-rule
    non-ambiguity deterministically, permutation-invariantly, and with zero RNG or sample-key ties (D06-25, D06-41).
    """
    lo_arr = np.asarray(low, dtype=np.float64).reshape(-1)
    hi_arr = np.asarray(high, dtype=np.float64).reshape(-1)
    n = int(lo_arr.size)
    off = float(offset)
    w_tot = float(whole)
    if n == 0 or hi_arr.size != n:
        return None
    if not (math.isfinite(off) and math.isfinite(w_tot) and bool(np.all(np.isfinite(lo_arr))) and bool(np.all(np.isfinite(hi_arr)))):
        return None
    hi_arr = np.maximum(lo_arr, hi_arr)
    # Clamp whole conservatively to sum(high) so tiny FP rounding can never shrink P illegally.
    w_eff = min(w_tot, float(np.sum(hi_arr)))
    tail = 0.5 * (1.0 - level)
    # The k-th smallest u is at least the corresponding low endpoint order
    # statistic, and at least the average after removing the n-k highest upper
    # endpoints. The latter uses the shared whole-sample constraint.
    k = _retained_samples(n, level)
    removed = float(np.partition(hi_arr, k - 1)[k:].sum())
    omission = max(omission_ceiling(lo_arr, off, level), n * ((w_eff - removed) / k) - off)
    corner_lo = analytic_dirichlet_quantile(lo_arr, tail, offset=off)
    if tolerance is not None and (omission <= tolerance or corner_lo > tolerance):
        return min(omission, corner_lo)
    bound = n * _chernoff_bound(lo_arr, hi_arr, w_eff, math.log(tail) - 1e-10) - off
    return min(omission, max(corner_lo, bound))
