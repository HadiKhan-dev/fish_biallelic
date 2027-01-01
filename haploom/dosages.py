"""Empirical dosage distributions for a marker interval of an experimental cross.

Estimate three unrestricted frequencies. A random-mating assumption would
force heterozygosity from the mean allele frequency, even when every member
of a cross has the same heterozygous genotype. Unobserved cells stay out of
the fit. At depth one the frequencies may be identified only through their
mean, so a regularized solution by itself is no evidence for three classes.
"""

import math

import numpy as np
from numba import njit, types
from numba.typed import Dict

from ._arrays import real_array, readonly

# Dirichlet(1.5, 1.5, 1.5) mode. A half count in each class regularizes
# empty samples, repeated copies and absence of an entire dosage.
_PRIOR = .5
# Below any resolution needed for genotype prediction. The relative
# bound protects the least frequent genotype in a large cohort.
_TOL = 1e-10


# A deletion usually moves q very little. The full fit supplies the first
# six moments of each directional score z. For h=z·delta, expand 1/(1+h)
# through degree five. The residual score is the true per-row score
# times h**6. Bound its inverse Hessian norm using the second moment
# already in the table, including when one rare row has high leverage.
# Outside the bound evaluate the same derivatives row by row.
_DEGREE = 6
_ROW_KEY = types.UniTuple(types.float64, 4)


@njit(cache=True, nogil=True)
def _moments(rows, mass, length, center, table):
    k = np.argmax(center)
    i, j = (k + 1) % 3, (k + 2) % 3
    table.fill(0.)
    xmax = ymax = 0.
    for r in range(length):
        a, b, c = rows[r, i], rows[r, j], rows[r, k]
        denominator = a*center[i] + b*center[j] + c*center[k]
        x, y = (a-c)/denominator, (b-c)/denominator
        xmax, ymax = max(xmax, abs(x)), max(ymax, abs(y))
        term = mass[r]
        for m in range(_DEGREE + 1):
            mixed = term
            for n in range(_DEGREE + 1 - m):
                table[m, n] += mixed
                mixed *= y
            term *= x
    return xmax, ymax


@njit(cache=True, nogil=True)
def _local(table, dx, dy):
    # The gradient uses the geometric series. Differentiating its
    # terms gives coefficients (m+n+1) for the negative Hessian.
    if dx == 0 and dy == 0:
        return table[1, 0], table[0, 1], table[2, 0], table[1, 1], table[0, 2]
    gx = gy = xx = xy = yy = 0.
    power = 1.
    for m in range(_DEGREE):
        term = power
        for n in range(_DEGREE - m):
            gx += term * table[m+1, n]
            gy += term * table[m, n+1]
            if m+n < _DEGREE-1:
                factor = (m+n+1) * term
                xx += factor * table[m+2, n]
                xy += factor * table[m+1, n+1]
                yy += factor * table[m, n+2]
                term = -dy * factor / (n+1)
        power *= -dx
    return gx, gy, xx, xy, yy


@njit(cache=True, nogil=True)
def _fit(rows, mass, length, start, table, xscale, yscale, removed, single, power):
    """Maximize sum w log(L.q) + prior sum log q over an open simplex.

    Eliminate the largest coordinate when forming the two-dimensional
    Newton step. Each fractional change in L.q is a weighted mean of
    those in q. If the largest fractional decrease is m, scaling the
    step by 1/(1+m) therefore keeps every term positive. The inequality
    log(1+x) >= x - x²/(2 min(1,1+x)) guarantees at least half of the
    scaled first-order gain. No backtracking or alternate optimizer.
    """
    q = start.copy()
    k = np.argmax(q)
    i, j = (k + 1) % 3, (k + 2) % 3
    for _ in range(100):
        u, v, w = q[i], q[j], q[k]
        g0, g1 = _PRIOR * (1/u - 1/w), _PRIOR * (1/v - 1/w)
        h01 = _PRIOR / (w * w)
        h00, h11 = h01 + _PRIOR / (u * u), h01 + _PRIOR / (v * v)
        dx, dy = u-start[i], v-start[j]
        near = False
        if len(removed):
            # Every h is a weighted mean of fractional changes in q.
            # The per-axis extrema can give a tighter bound.
            fraction = max(abs(dx)/start[i], abs(dy)/start[j], abs(dx+dy)/start[k])
            rho = min(fraction, xscale*abs(dx) + yscale*abs(dy))
            # Sum w*h² by contraction. Allow for cancellation of the
            # mixed term, whose magnitude cannot exceed the diagonal.
            diagonal = table[2, 0]*dx*dx + table[0, 2]*dy*dy
            mixed = 2.*table[1, 1]*dx*dy
            variance = max(0., diagonal+mixed) + 4.*np.finfo(np.float64).eps*(length+1)*diagonal
            # Cauchy-Schwarz bounds the squared score error by this
            # moment times rho**10. The removed row contributes at
            # most its weight/prior of the regularized curvature. Sum
            # that bound across the deleted measurement group. Include the
            # prior displacement so the series stays local even if
            # the data are nearly flat along this direction.
            bound = (1.+power/_PRIOR) * (variance + _PRIOR*fraction*fraction)
            near = bound * rho**(2*(_DEGREE-1)) <= (_TOL/4)**2
        if near:
            gx, gy, xx, xy, yy = _local(table, dx, dy)
            g0 += gx
            g1 += gy
            h00 += xx
            h01 += xy
            h11 += yy
        # The local expansion includes all rows. Subtract the omitted
        # terms exactly. The direct sum already uses their reduced mass.
        for z in range(len(removed) if near else length):
            r = removed[z] if near else z
            a, b, c = rows[r, i], rows[r, j], rows[r, k]
            inv = 1. / (a*u + b*v + c*w)
            x, y = (a-c) * inv, (b-c) * inv
            factor = -single[r] if near else mass[r]
            wx, wy = factor * x, factor * y
            g0 += wx
            g1 += wy
            h00 += wx * x
            h01 += wx * y
            h11 += wy * y
        det = h00*h11 - h01*h01
        du = (h11*g0 - h01*g1) / det
        dv = (h00*g1 - h01*g0) / det
        dw = -du - dv
        m = max(-du/u, -dv/v, -dw/w)
        if max(m, du/u, dv/v, dw/w) <= _TOL:
            return q
        step = 1. / (1 + m)
        q[i] = u + step * du
        q[j] = v + step * dv
        q[k] = w + step * dw
    raise ValueError("dosage distribution did not converge")


@njit(cache=True, nogil=True)
def _cohort(log_gl, observed, weights, full, omitted, order, cuts):
    n, sites = observed.shape
    uniform = np.full(3, 1/3)
    rows = np.empty((n, 3))
    mass = np.empty(n)
    single = np.empty(n)
    group = np.empty(n, np.int64)
    fits = np.empty((n, 3))
    ready = np.empty(n, np.bool_)
    copies = np.empty(n, np.int64)
    deleted = np.empty(n, np.int64)
    table = np.empty((_DEGREE+1, _DEGREE+1))
    for site in range(sites):
        # Exactly equal likelihood ratios with equal weights have one
        # deletion fit. The counts of other classes need no alteration.
        lookup = Dict.empty(_ROW_KEY, types.int64)
        length = 0
        for r in range(n):
            a, b, c = log_gl[r, site]
            peak = max(a, b, c)
            if not math.isfinite(peak) or math.isnan(a) or math.isnan(b) or math.isnan(c):
                raise ValueError("each cell needs finite support and no NaN or positive infinity")
            if not observed[r, site] or weights[r] == 0 or a == b == c:
                group[r] = -1  # A flat likelihood adds a constant.
                continue
            key = a-peak, b-peak, c-peak, weights[r]
            group[r] = lookup.get(key, length)
            slot = group[r]
            if slot == length:
                lookup[key] = slot
                rows[slot, 0] = math.exp(key[0])
                rows[slot, 1] = math.exp(key[1])
                rows[slot, 2] = math.exp(key[2])
                single[slot] = weights[r]
                copies[slot] = 0
                ready[slot] = False
                length += 1
            copies[slot] += 1
            mass[slot] = single[slot]*copies[slot]
        q = _fit(rows, mass, length, uniform, table, 0., 0., deleted[:0], single, 0.)
        full[site] = q
        if omitted.size:
            sx, sy = _moments(rows, mass, length, q, table)
            # One set of likelihoods, moments and compressed multiplicities
            # per marker. A group changes only the slots that it occupies.
            for j in range(len(cuts)-1):
                a, b = cuts[j], cuts[j+1]
                count = 0
                power = 0.
                for p in range(a, b):
                    s = group[order[p]]
                    if s >= 0:
                        deleted[count] = s
                        count += 1
                        power += single[s]
                if not count:
                    result = q
                elif count == 1 and ready[deleted[0]]:
                    result = fits[deleted[0]]
                else:
                    for s in deleted[:count]:
                        copies[s] -= 1
                        mass[s] = single[s]*copies[s]
                    result = _fit(rows, mass, length, q, table, sx, sy, deleted[:count], single, power)
                    for s in deleted[:count]:
                        copies[s] += 1
                        mass[s] = single[s]*copies[s]
                    if count == 1:
                        fits[deleted[0]] = result
                        ready[deleted[0]] = True
                for p in range(a, b):
                    omitted[order[p], site] = result


def exclusion_groups(n, components=None):
    """Sorted measurement units, with consecutive offsets for every deletion."""
    if components is None or n < 2:
        return np.arange(n), np.arange(n+1)
    order = np.argsort(components, kind="stable")
    group = components[order]
    cuts = np.r_[0, 1+np.flatnonzero(group[1:] != group[:-1]), n]
    return order, cuts


def cohort(log_gl, observed, weights=None, *, leave_one_out=False, components=None):
    """Return [sites,3] dosage frequencies and optional [samples,sites,3] exclusions.

    Inputs are log likelihoods in ALT dosage order 0, 1, 2 (any common
    cell offset), a [samples,sites] observation mask, and optional sample
    weights in [0,1] multiplying each log term. A missing or zero-weight
    sample gets the full law when omitted. With no evidence return the
    symmetric prior. Grouped observations receive the law fitted without
    their entire component. Solve one deletion per distinct singleton
    observation and one per overlapping component. Working memory
    is linear in samples outside the input and requested tile results.
    """
    values = real_array(log_gl, "log likelihoods")
    seen = np.asarray(observed)
    if seen.ndim != 2 or seen.dtype.kind != "b" or values.shape != (*seen.shape, 3):
        raise ValueError("supply one likelihood triple and one observation flag per sample and site")
    n, sites = seen.shape
    w = np.ones(n) if weights is None else real_array(weights, "sample weights")
    if w.shape != (n,) or not np.all((0 <= w) & (w <= 1)):
        raise ValueError("expected one weight in [0,1] per sample")
    full = np.empty((sites, 3))
    omitted = np.empty((n if leave_one_out else 0, sites, 3))
    args = readonly(values, float), readonly(seen, bool)
    _cohort(*args, readonly(w, float), full, omitted, *exclusion_groups(n, components))
    return full, omitted if leave_one_out else None
